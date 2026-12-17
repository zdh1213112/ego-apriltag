"""Recover synchronized gripper poses from round-trip tracks on the printed faces."""
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from ego_blurred_faces import visible_face
from ego_pattern_recovery import NATIVE_ORDER
from track_ego_apriltag import project_pose


def track_face(images, camera, points, poses, *, adaptive=False):
    """Intersect feature rays with the starting face and verify them at the opposite anchor."""
    start, end = poses
    quad = project_pose(camera, start[:3, :3], start[:3, 3], points) - .5
    finish = project_pose(camera, end[:3, :3], end[:3, 3], points) - .5
    if not all(visible_face(np.float32(q[NATIVE_ORDER]), images[0].shape) for q in (quad, finish)):
        return None
    margin = 55 + np.linalg.norm(finish.mean(0) - quad.mean(0)) * .35
    low = np.maximum(np.floor(np.minimum(quad.min(0), finish.min(0)) - margin).astype(int), 0)
    high = np.minimum(np.ceil(np.maximum(quad.max(0), finish.max(0)) + margin).astype(int), images[0].shape[::-1])
    x, y = low
    crops = [im[y:high[1], x:high[0]] for im in images]
    width = 15
    if adaptive:
        travel = np.linalg.norm(finish.mean(0) - quad.mean(0)) / (len(images) - 1)
        width = int(np.clip(.65 * travel + 11, 15, 35)) | 1
        crops = [cv2.normalize(cv2.GaussianBlur(im, (3, 3), .6), None, 20, 235, cv2.NORM_MINMAX)
                 for im in crops]
    mask = np.zeros(crops[0].shape, np.uint8)
    # Inside the tag only. Exterior edges can follow the hand or the background.
    poly = (quad - quad.mean(0)) * .93 + quad.mean(0) - low
    cv2.fillConvexPoly(mask, np.int32(np.round(poly)), 255)
    p = cv2.goodFeaturesToTrack(crops[0], 40, .02, 2.5, mask=mask, blockSize=3)
    if p is None or len(p) < 5:
        return None
    rays = camera.unproject(p[:, 0] + low + .5) @ camera.R @ start[:3, :3]
    origin = (camera.center - start[:3, 3]) @ start[:3, :3]
    normal = np.cross(points[1] - points[0], points[3] - points[0])
    distance = (points[0] - origin) @ normal / (rays @ normal)
    xyz = origin + distance[:, None] * rays
    expected = project_pose(camera, end[:3,:3], end[:3,3], xyz)
    coords = [p[:, 0] + low + .5]
    good = distance > 0
    opt = dict(winSize=(width, width), maxLevel=3, criteria=(3, 25, .02))
    velocity = np.float32((finish.mean(0)-quad.mean(0))/(len(images)-1))
    for prev, curr in zip(crops, crops[1:]):
        dst, ok, _ = cv2.calcOpticalFlowPyrLK(prev, curr, p, np.float32(p + velocity),
                                               flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **opt)
        back, rev, _ = cv2.calcOpticalFlowPyrLK(curr, prev, dst, p.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **opt)
        good &= ok.ravel().astype(bool) & rev.ravel().astype(bool) & (np.linalg.norm((back-p)[:,0], axis=1) < .9)
        if good.sum() < 5:
            return None
        velocity = np.median((dst-p)[good], axis=0)
        p = dst
        coords.append(p[:, 0] + low + .5)
    good &= np.linalg.norm(coords[-1] - expected, axis=1) <= 1.6
    if good.sum() < 5:
        return None
    return xyz[good], np.array(coords)[:, good]


def fit_features(hits, cameras, seed):
    """Fit the same gripper pose to all synchronized camera features."""
    obs = []
    for name in sorted({h[0] for h in hits}):
        group = [h for h in hits if h[0] == name]
        obs.append((cameras[name], np.concatenate([h[3] for h in group]), np.concatenate([h[4] for h in group])))
    def residual(x):
        R = Rotation.from_rotvec(x[:3]).as_matrix() @ seed[:3,:3]
        t = x[3:] + seed[:3,3]
        return np.concatenate([(project_pose(cam, R, t, xyz) - xy).ravel() for cam, xyz, xy in obs])
    fit = least_squares(residual, np.zeros(6), loss='soft_l1', f_scale=.65, max_nfev=30)
    pose = seed.copy()
    pose[:3,:3] = Rotation.from_rotvec(fit.x[:3]).as_matrix() @ seed[:3,:3]
    pose[:3,3] += fit.x[3:]
    return pose


def features_error(hits, cameras, pose):
    return np.concatenate([np.linalg.norm(project_pose(cameras[cam], pose[:3,:3], pose[:3,3], xyz) - xy, axis=1)
                           for cam, tag, direction, xyz, xy in hits])


def verified_texture(hits, cameras, seed, max_error):
    from ego_turn_refit import pose_difference

    views = sorted({h[0] for h in hits})
    tags = sorted({h[1] for h in hits})
    if len(views) < 3 or len(tags) < 2 or {h[2] for h in hits} != {0, 1}:
        return None
    pose = fit_features(hits, cameras, seed)
    residual = features_error(hits, cameras, pose)
    rms = float(np.sqrt(np.mean(residual**2)))
    if rms > min(1.15, max_error):
        return None
    checks = {}
    for field, key in enumerate(("camera", "tag", "direction")):
        worst = np.zeros(3)
        for held in sorted({h[field] for h in hits}):
            subset = [h for h in hits if h[field] != held]
            if len({h[0] for h in subset}) < 2:
                return None
            fitted = fit_features(subset, cameras, pose)
            omitted = [h for h in hits if h[field] == held]
            # Each individual patch must agree. A large clear face must not hide an outlier.
            px = max(np.sqrt(np.mean(features_error([h], cameras, fitted)**2)) for h in omitted)
            worst = np.maximum(worst, [*pose_difference(pose, fitted), px])
        if np.any(worst > [3., 3., min(1.8, max_error)]):
            return None
        checks[key] = worst.tolist()
    return pose, dict(n_views=len(views), source_tag_ids=tags, source_rms=rms,
                      holdouts_mm_deg_px=checks, feature_observations=len(residual))


def candidate_windows(rows, data, excluded):
    from ego_turn_refit import pose_difference, predict_pose

    times = data["timestamp_us"]
    if len(times) < 3:
        return
    steps = np.diff(times)
    if steps.min() <= 0:
        raise ValueError("Texture tracking requires increasing timestamps")
    max_step = min(100000, 1.6 * np.median(steps))
    visual = np.isin(data["status"], ("measured", "flow_only"))
    tags = np.array([int(r.get("n_valid_tags", 0)) for r in rows])
    views = np.array([int(r["n_views"]) for r in rows])
    strong = np.flatnonzero(visual & (tags >= 2) & (views >= 2))
    poses = data["T_cam0_global_filtered"]
    for start, end in zip(strong, strong[1:]):
        if (not 1 < end - start <= 24 or times[end] - times[start] > 800000
                or steps[start:end].max() > max_step or not excluded.isdisjoint(range(start, end+1))):
            continue
        targets = []
        for i in range(start+1, end):
            if not visual[i]:
                targets.append(i)
            elif tags[i] == 1:
                guide = predict_pose(poses, times, start, end, i)
                if pose_difference(poses[i], guide)[1] >= 4:
                    targets.append(i)
        if targets:
            yield int(start), int(end), targets


def recover_texture(rows, data, context, tracking, tracking_dir, layout, excluded, sync_us, max_error, all_ids, *, adaptive=False, expanded=False):
    from pathlib import Path
    from ego_blurred_faces import native_seeds
    from ego_bracket_images import face_points
    from ego_turn_refit import pose_difference, predict_pose
    from track_ego_apriltag import STREAMS, matched_frame_indices, read_matched_frames

    windows = list(candidate_windows(rows, data, excluded))
    if adaptive:
        # Never track across an interpolated pose or mix a gap with a possible flip.
        selected_windows = []
        for a, b, targets in windows:
            states = data["status"][a+1:b]
            if np.all(states == "lost"):
                selected_windows.append((a, b, targets))
            elif b-a <= 4 and np.isin(states, ("measured", "flow_only")).all():
                poses = data["T_cam0_global_filtered"]
                times = data["timestamp_us"]
                flips = [i for i in targets if pose_difference(poses[i], predict_pose(poses, times, a, b, i))[1] >= 10.]
                if flips:
                    selected_windows.append((a, b, flips))
        windows = selected_windows
    if not windows:
        return {}
    metadata, cameras, clock = context
    recording = Path(tracking["recording"])
    stamps = data["timestamp_us"]
    if not np.array_equal(stamps, clock["cam_0"][:len(stamps)]):
        raise ValueError("Texture tracking and recording timestamps differ")
    poses = data["T_cam0_global_filtered"]
    geometry = {v: face_points(layout, tracking["tagsize_m"], v)[1] for v in (True, False)}
    hits = {i: [] for _, _, targets in windows for i in targets}
    native = {i: [] for i in hits}
    for name, stream in STREAMS.items():
        indices = matched_frame_indices(stamps, clock[name], sync_us)
        decodes = native_seeds(tracking_dir.parent/"detections", name, indices, clock[name], recording,
                               tracking["family"], geometry[True].keys() | geometry[False].keys())
        for tag, frames in decodes.items():
            for i in hits.keys() & frames.keys():
                native[i].append((name, tag, np.asarray(frames[i])))
        cap = cv2.VideoCapture(str(recording / metadata["files"]["video_" + stream]))
        try:
            if not cap.isOpened():
                raise OSError(f"Unable to open synchronized video for {name}")
            for a, b, targets in windows:
                selected = indices[a:b+1]
                if selected.min() < 0 or np.any(np.diff(selected) != 1):
                    continue
                images = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in read_matched_frames(cap, selected, name)]
                for direction, (start, end, step) in enumerate(((a, b, 1), (b, a, -1))):
                    tags = rows[start]["source_tag_ids"]
                    if isinstance(tags, str):
                        tags = [int(t) for t in tags.split(";") if t]
                    points = geometry[rows[start].get("layout_variant") == "validated"]
                    for tag in tags:
                        trace = track_face(images[::step], cameras[name], points[tag], (poses[start], poses[end]),
                                           adaptive=adaptive)
                        if trace is None:
                            continue
                        xyz, xy = trace
                        for i in targets:
                            hits[i].append((name, tag, direction, xyz, xy[abs(i-start)]))
        finally:
            cap.release()
    accepted = {}
    for a, b, targets in windows:
        for i in targets:
            solved = verified_texture(hits[i], cameras, predict_pose(poses, stamps, a, b, i), max_error)
            if solved is None:
                continue
            pose, details = solved
            existing = data["status"][i] in ("measured", "flow_only")
            if adaptive:
                if details["n_views"] < 4 or len(details["source_tag_ids"]) < 3:
                    continue
                # Check independent camera, tag and time-direction fits before accepting a retry.
                if existing or not expanded:
                    if details["source_rms"] > .75 or any(
                            np.any(np.asarray(check) > [1.5, 1.5, 1.5])
                            for check in details["holdouts_mm_deg_px"].values()):
                        continue
                if existing and pose_difference(pose, predict_pose(poses, stamps, a, b, i))[1] > 3.:
                    continue
                details["adaptive_flow"] = True
                details["corrected_existing"] = bool(existing)
            variants = [rows[i].get("layout_variant") == "validated"] if existing else [
                rows[a].get("layout_variant") == "validated", rows[b].get("layout_variant") == "validated"]
            models = [geometry[v] for v in set(variants)]
            # Retain a previously refined translation unless three independent decodes
            # also confirm the full texture pose within the normal depth tolerance.
            refit_position = (adaptive and existing and len({n for n, _, _ in native[i]}) >= 3
                              and pose_difference(poses[i], pose)[0] <= 3.)
            outputs = {}
            for stream in ("raw", "filtered"):
                candidate = pose.copy()
                if existing:
                    old = data["T_cam0_global_" + stream][i]
                    if pose_difference(old, pose)[1] < (10. if adaptive else 3.):
                        break
                    if adaptive and stream == "raw":
                        # Preserve the original measurement for audit.
                        outputs[stream] = old.copy()
                        continue
                    if not refit_position:
                        candidate[:3, 3] = old[:3, 3]
                    # Require both independently tracked directions to support the angular correction.
                    for direction in (0, 1):
                        group = [h for h in hits[i] if h[2] == direction]
                        before, after = [np.sqrt(np.mean(features_error(group, cameras, p)**2))
                                         for p in (old, candidate)]
                        if adaptive:
                            if before - after < 3. or after > min(1.8, max_error):
                                break
                        elif before - after < .35 or after > min(1.3, max_error):
                            break
                    else:
                        outputs[stream] = candidate
                else:
                    outputs[stream] = candidate
                if any(tag not in points or np.sqrt(np.mean(np.sum((project_pose(cameras[name], candidate[:3,:3],
                       candidate[:3,3], points[tag]) - corners)**2, axis=1))) > min(1.5 if refit_position else 2.5, max_error)
                       for name, tag, corners in native[i] for points in models):
                    break
            else:
                if len(outputs) == 2:
                    accepted[i] = (outputs, dict(details, guide_frames=[a, b], orientation_only=bool(existing and not refit_position),
                                                  previous_source=rows[i].get("pose_source")))
    if adaptive:
        return accepted
    # Search the unresolved exposures directly for blurred printed patterns. A single
    # tracked face may initialize the search, but cannot validate the resulting pose.
    from ego_photometric_pose import ExposurePatterns, crop_faces, photometric_pose

    pending = {}
    for a, b, targets in windows:
        for i in targets:
            if i in accepted:
                continue
            existing = data["status"][i] in ("measured", "flow_only")
            variant = rows[i if existing else a].get("layout_variant") == "validated"
            seed = poses[i] if existing else predict_pose(poses, stamps, a, b, i)
            if not existing and len({h[0] for h in hits[i]}) >= 2:
                seed = fit_features(hits[i], cameras, seed)
            pending[i] = (a, b, seed, existing, geometry[variant], variant)
    if not pending:
        return accepted
    patterns = ExposurePatterns(tracking["family"], all_ids)
    ordered = sorted(pending)
    for start in range(0, len(ordered), 32):
        indices = ordered[start:start+32]
        images = {i: {} for i in indices}
        for name, stream in STREAMS.items():
            selected = matched_frame_indices(stamps[indices], clock[name], sync_us)
            cap = cv2.VideoCapture(str(recording / metadata["files"]["video_" + stream]))
            try:
                for i, frame in zip(indices, read_matched_frames(cap, selected, name)):
                    if frame is not None:
                        _, _, seed, _, points, _ = pending[i]
                        crop = crop_faces(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cameras[name], seed, points)
                        if crop is not None:
                            images[i][name] = crop
            finally:
                cap.release()
        for i in indices:
            a, b, seed, existing, points, variant = pending[i]
            original = {stream: data["T_cam0_global_" + stream][i] for stream in ("raw", "filtered")} if existing else {}
            crops = images.pop(i)
            tags = rows[i]["source_tag_ids"]
            if isinstance(tags, str):
                tags = [int(t) for t in tags.split(";") if t]
            reference_center = (existing and int(rows[i]["n_views"]) >= 2 and
                                list(tags) == [layout["reference_tag_id"]] and
                                np.linalg.norm(original["raw"][:3,3]-original["filtered"][:3,3]) < 1.e-8)
            result = photometric_pose(crops, cameras, points, patterns, seed, original, max_error,
                                      reference_center=reference_center)
            if result is None:
                continue
            outputs, info = result
            errors = [np.sqrt(np.mean(np.sum((project_pose(cameras[n], p[:3,:3], p[:3,3], points[tag])-uv)**2,
                                             axis=1))) for n, tag, uv in native[i] for p in outputs.values() if tag in points]
            if any(tag not in points for _, tag, _ in native[i]) or (errors and max(errors) > min(2.5, max_error)):
                continue
            accepted[i] = outputs, dict(info, guide_frames=[a,b], orientation_only=bool(existing),
                                        previous_source=rows[i].get("pose_source"), validated_layout=variant,
                                        source_rms=float(np.sqrt(np.mean(np.square(errors)))) if errors else None)
    return accepted

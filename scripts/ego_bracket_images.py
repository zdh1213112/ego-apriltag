"""Current-frame checks used to constrain offline gripper interpolation and monocular depth."""
import json

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from ego_blurred_faces import BlurredFaces, fit_corners, stereo_seed, visible_face
from ego_pattern_recovery import NATIVE_ORDER, PatternDecoder, collect_patterns
from track_ego_apriltag import (
    STREAMS, matched_frame_indices, object_points, project_pose, read_matched_frames,
)


def face_points(alignment, size, validated=False):
    key = "validated_T_reference_tag" if validated and "validated_T_reference_tag" in alignment else "T_reference_tag"
    offsets = {int(tag): np.asarray(value) for tag, value in alignment[key].items()}
    points = {tag: object_points(size) @ T[:3,:3].T + T[:3,3] for tag,T in offsets.items()}
    return offsets, points


def reread_short_gaps(rows, guides, context, recording, layout, size, family, all_ids, sync_us, max_error):
    """Fit original-pixel rereads and cross-check two disjoint stereo estimates."""
    if not guides:
        return {}
    metadata, cameras, times = context
    offsets, points = face_points(layout, size, validated=True)
    decoder = PatternDecoder(family, sorted(all_ids))
    hits = {i: [] for i in guides}
    for name, camera in cameras.items():
        capture = cv2.VideoCapture(str(recording / metadata["files"]["video_" + STREAMS[name]]))
        try:
            collect_patterns(capture, camera, times[name], rows, guides, decoder, points, sync_us, hits)
        finally:
            capture.release()

    accepted = {}
    for i, observations in hits.items():
        observations = [o for o in observations if o["tag_id"] in points and o["hamming"] <= 1
                        and o["correlation"] >= .80]
        pose, audit = verify_stereo_reread(observations, cameras, offsets, points,
                                         layout["reference_tag_id"], size, max_error)
        if pose is None:
            continue
        prior = guides[i][0]
        shift = np.linalg.norm(pose[:3, 3] - prior[:3, 3])
        angle = Rotation.from_matrix(prior[:3, :3].T @ pose[:3, :3]).magnitude()
        if shift <= .004 and angle <= np.deg2rad(4):
            accepted[i] = pose, dict(audit, guide_shift_mm=float(shift*1000), guide_angle_deg=float(np.rad2deg(angle)))
    return accepted


def verify_stereo_reread(observations, cameras, offsets, points, reference, size, max_error):
    names = sorted(cameras)
    reference_views = {o["camera"] for o in observations if o["tag_id"] == reference and o["hamming"] == 0}
    tags = {o["tag_id"] for o in observations}
    if (len(names) != 4 or reference_views != set(names) or len(tags) < 2
            or len({(o["camera"], o["tag_id"]) for o in observations}) != len(observations)):
        return None, None

    def fit(group):
        seed = stereo_seed(group, cameras, offsets, size)
        return fit_corners(group, cameras, points, seed) if seed is not None else None

    joint = fit(observations)
    if joint is None or max(joint[1]) > min(1.5, max_error):
        return None, None
    pose, errors = joint
    for name in names[1:]:
        pair = {names[0], name}
        groups = [[o for o in observations if (o["camera"] in pair) == keep] for keep in (True, False)]
        if any(len({o["tag_id"] for o in group}) < 2 for group in groups):
            continue
        fits = [fit(group) for group in groups]
        if any(f is None or max(f[1]) > min(1.5, max_error) for f in fits):
            continue
        A, B = (f[0] for f in fits)
        split_mm = float(np.linalg.norm(A[:3, 3] - B[:3, 3]) * 1000)
        split_deg = float(np.rad2deg(Rotation.from_matrix(A[:3, :3].T @ B[:3, :3]).magnitude()))
        if split_mm > 3. or split_deg > 3.:
            continue
        held_out = []
        for estimate, other in zip((A, B), reversed(groups)):
            for hit in other:
                pixel = project_pose(cameras[hit["camera"]], estimate[:3, :3], estimate[:3, 3], points[hit["tag_id"]])
                held_out.append(np.sqrt(np.mean((pixel - hit["corners"])**2)))
        if max(held_out) <= min(1.5, max_error):
            return pose, dict(n_views=4, source_tag_ids=sorted(tags), source_rms=float(np.sqrt(np.mean(errors**2))),
                              stereo_pairs=[sorted(pair), sorted(set(names) - pair)],
                              stereo_shift_mm=split_mm, stereo_angle_deg=split_deg, held_out_px=float(max(held_out)))
    return None, None


def matching_decodes(tag, index, timestamp, tracking, cameras, sync_us, observations):
    """Read the selected tag's native corners at this acquisition time."""
    if tag not in observations:
        observations[tag] = {}
        for name in cameras:
            path = tracking/f"tag_{tag}"/f"selected_observations_{name}.json"
            if path.exists():
                observations[tag][name] = json.loads(path.read_text())["frames"]
    seen = []
    for name, frames in observations[tag].items():
        if index >= len(frames) or frames[index] is None:
            continue
        obs = frames[index]
        if (obs["tag_id"] == tag and obs["camera"] == name and obs["source"] == "decoded" and
                obs["hamming"] == 0 and abs(obs["timestamp_us"]-timestamp) <= sync_us):
            seen.append((cameras[name], np.asarray(obs["corners"])))
    return seen


def refine_monocular_depth(rows, poses, t, tracking, cameras, points, sync_us, excluded):
    """Correct depth along the observed ray only between nearby multiview anchors."""
    views = np.array([int(r["n_views"]) for r in rows])
    visual = np.array([r["status"] in ("measured", "flow_only") for r in rows])
    single = np.flatnonzero((views == 1) & visual)
    observations = {}
    accepted = {}
    for run in np.split(single, np.flatnonzero(np.diff(single) != 1)+1):
        if not len(run) or len(run) > 3 or not excluded.isdisjoint(run):
            continue
        a, b = int(run[0])-1, int(run[-1])+1
        if (a < 1 or b >= len(rows)-1 or t[b]-t[a] > .15 or
                not np.all((views[[a-1,a,b,b+1]] >= 2) & visual[[a-1,a,b,b+1]])):
            continue
        secant = (poses[b,:3,3]-poses[a,:3,3])/(t[b]-t[a])
        va = (poses[a,:3,3]-poses[a-1,:3,3])/(t[a]-t[a-1])
        vb = (poses[b+1,:3,3]-poses[b,:3,3])/(t[b+1]-t[b])
        if max(np.linalg.norm(va-secant),np.linalg.norm(vb-secant))*(t[b]-t[a])*.25 > .005:
            continue
        for i in run:
            row = rows[i]
            tags = row["source_tag_ids"]
            if isinstance(tags, str):
                tags = [int(x) for x in tags.split(";") if x]
            if len(tags) != 1 or tags[0] not in points:
                continue
            tag = tags[0]
            seen = matching_decodes(tag, i, int(row["timestamp_us"]), tracking, cameras, sync_us, observations)
            if len(seen) != 1:
                continue
            camera, pixels = seen[0]
            R, center = poses[i,:3,:3], poses[i,:3,3]
            ray = center + R @ points[tag].mean(0) - camera.center
            ray /= np.linalg.norm(ray)
            desired = poses[a,:3,3] + (t[i]-t[a])*secant - center
            along = desired @ ray
            if not .003 < abs(along) < .05 or np.linalg.norm(desired-along*ray) > .006:
                continue
            corrected = center + ray*along
            projected = project_pose(camera, R, corrected, points[tag])
            rms = np.sqrt(np.mean((projected-pixels)**2))
            if rms > 1.25:
                continue
            accepted[int(i)] = (corrected, dict(left=a, right=b, camera=camera.id, shift_mm=1000*along, rms_px=float(rms)))
    return accepted


def refine_bracketed_depth(rows, data, cameras, tracking, layout, size, sync_us, max_error, excluded):
    """Estimate depth on a decoded bearing from six neighbouring multiview observations."""
    views = np.array([int(row["n_views"]) for row in rows])
    stamps = data["timestamp_us"]
    poses = data["T_cam0_global_filtered"]
    visual = np.isin(data["status"], ("measured", "flow_only"))
    anchors = visual & (views >= 2)
    candidates = np.flatnonzero(visual & (views == 1))
    cache, geometry, result = {}, {}, {}
    offsets = np.array([-3, -2, -1, 1, 2, 3])
    for i in candidates:
        if i < 3 or i+3 >= len(rows) or not excluded.isdisjoint(range(i-3, i+4)):
            continue
        near = i + offsets
        steps = np.diff(stamps[i-3:i+4])
        if not anchors[near].all() or min(steps) <= 0 or max(steps) > min(52000, 1.6*np.median(steps)):
            continue
        dt = (stamps[near] - stamps[i]) / np.median(steps)
        center = poses[i, :3, 3]
        displacements = poses[near, :3, 3] - center
        if not np.isfinite(displacements).all():
            continue
        basis = np.column_stack((np.ones(6), dt, dt*dt))
        fit = np.linalg.lstsq(basis, displacements, rcond=None)[0]
        if np.max(np.linalg.norm(basis @ fit - displacements, axis=1)) > .002:
            continue
        # Omit each symmetric pair in turn. A stop or reversal without sufficient
        # multiview support must not propagate a depth correction to this frame.
        checks = []
        for radius in (1, 2, 3):
            keep = np.abs(offsets) != radius
            estimate = np.linalg.lstsq(basis[keep], displacements[keep], rcond=None)[0][0]
            checks.append(np.linalg.norm(estimate-fit[0]))
        if max(checks) > .0015 or not .003 < np.linalg.norm(fit[0]) < .05:
            continue
        tags = rows[i]["source_tag_ids"]
        if isinstance(tags, str):
            tags = [int(t) for t in tags.split(";") if t]
        if len(tags) != 1:
            continue
        tag = tags[0]
        seen = matching_decodes(tag, i, int(stamps[i]), tracking, cameras, sync_us, cache)
        if len(seen) != 1:
            continue
        validated = rows[i].get("layout_variant") == "validated"
        if validated not in geometry:
            geometry[validated] = face_points(layout, size, validated)[1]
        if tag not in geometry[validated]:
            continue
        points = geometry[validated][tag]
        camera, pixels = seen[0]
        rotation = poses[i, :3, :3]
        ray = center + rotation @ points.mean(0) - camera.center
        distance = np.linalg.norm(ray)
        if not np.isfinite(distance) or distance < 1e-6:
            continue
        ray /= distance
        step = ray @ fit[0]
        if abs(step) < .003 or np.linalg.norm(fit[0] - step*ray) > .003:
            continue
        corrected = center + step*ray
        corners = project_pose(camera, rotation, corrected, points)
        rms = float(np.sqrt(np.mean((corners-pixels)**2)))
        if rms <= min(1.25, max_error):
            result[int(i)] = corrected, dict(camera=camera.id, tag_id=int(tag), anchors=near.tolist(),
                                            shift_mm=float(step*1000), rms_px=rms,
                                            omitted_pair_mm=float(max(checks)*1000))
    return result


def image_bridges(data, t, max_frames, excluded, tracking, recording, context, layout, size, all_ids):
    """Test two-sided interpolants against identifiable faces in synchronous original pixels."""
    metadata, cameras, times = context
    stamp = data["timestamp_us"]
    if not np.array_equal(stamp, times["cam_0"][:len(stamp)]):
        raise ValueError("Video timestamps do not match the input trajectory")
    status, pose = data["status"], data["T_cam0_global_filtered"]
    visual = np.flatnonzero(np.isin(status, ("measured", "flow_only")))
    proposals = {}
    cadence = np.median(np.diff(t)) if len(t)>1 else 0.
    for a, b in zip(visual[:-1], visual[1:]):
        if not 1 <= b-a-1 <= max_frames or not excluded.isdisjoint(range(a+1,b)):
            continue
        gap = [i for i in range(a+1,b) if status[i] == "lost"]
        span = t[b]-t[a]
        if not gap or span > .65 or np.max(np.diff(t[a:b+1])) > 1.6*cadence:
            continue
        rotation = Rotation.from_matrix(pose[a,:3,:3].T @ pose[b,:3,:3]).as_rotvec()
        if np.linalg.norm(rotation)>1.6 or np.linalg.norm(pose[b,:3,3]-pose[a,:3,3])/span > 3.:
            continue
        for i in gap:
            u = (t[i]-t[a])/span
            T = np.eye(4)
            T[:3,:3] = pose[a,:3,:3] @ Rotation.from_rotvec(u*rotation).as_matrix()
            T[:3,3] = (1-u)*pose[a,:3,3]+u*pose[b,:3,3]
            proposals[i] = (T, int(a), int(b))
    if not proposals:
        return {}, {}
    offsets, points = face_points(layout,size,validated=True)
    matcher = BlurredFaces(tracking["family"], sorted(all_ids))
    ids = np.array(list(proposals))
    hits = {i:[] for i in ids}
    for name, camera in cameras.items():
        indices = matched_frame_indices(stamp[ids], times[name], tracking.get("max_sync_us", 1000))
        cap = cv2.VideoCapture(str(recording/metadata["files"]["video_"+STREAMS[name]]))
        try:
            for i, frame in zip(ids, read_matched_frames(cap,indices,name)):
                if frame is None:
                    continue
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                T,a,b = proposals[i]
                for tag, xyz in points.items():
                    project = lambda X: project_pose(camera, X[:3,:3], X[:3,3], xyz)
                    initial = project(T)
                    quad = np.float32(initial[NATIVE_ORDER]-.5)
                    if not visible_face(quad,gray.shape):
                        continue
                    movement = (project(pose[b]).mean(0)-project(pose[a]).mean(0))/(b-a)
                    matched = matcher.locate(gray,tag,quad,movement)
                    if matched is None:
                        continue
                    corners, quality = matched
                    native = corners[NATIVE_ORDER]+.5
                    if quality["core"] < .80 or quality["identity_margin"] < .16:
                        continue
                    hits[i].append(dict(camera=name,tag_id=tag,corners=native,
                                        rms=float(np.sqrt(np.mean((native-initial)**2)))))
        finally:
            cap.release()
    accepted, evidence = {}, {}
    for i, observations in hits.items():
        if not observations or max(o["rms"] for o in observations) > min(1.5, tracking.get("max_reprojection", 2.5)):
            continue
        views = {o["camera"] for o in observations}
        tags = {o["tag_id"] for o in observations}
        if len(views) < 2 or (len(views) < 3 and len(tags) < 2):
            continue
        T,a,b = proposals[i]
        # Each stereo face must independently agree with the interpolated rigid pose.
        errors = []
        for tag in tags:
            group = [o for o in observations if o["tag_id"] == tag]
            if len(group) < 2:
                continue
            stereo = stereo_seed(group,cameras,offsets,size)
            if stereo is None:
                errors.append((np.inf,np.inf))
                continue
            errors.append((1000*np.linalg.norm(stereo[:3,3]-T[:3,3]),
                           np.degrees(Rotation.from_matrix(T[:3,:3].T @ stereo[:3,:3]).magnitude())))
        if not errors or (len(views)==2 and len(errors)<2):
            continue
        mm, deg = np.max(errors,axis=0)
        if mm <= 4 and deg <= 5:
            accepted[int(i)] = (T,a,b)
            evidence[int(i)] = dict(views=sorted(views),tags=sorted(tags),max_center_mm=mm,max_angle_deg=deg)
    return accepted, evidence

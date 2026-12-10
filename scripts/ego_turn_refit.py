"""Recheck large single-face pose jumps against independent faces in the same exposure."""
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from ego_blurred_faces import BlurredFaces, fit_corners, multitag_seed, native_seeds, stereo_seed, visible_face
from ego_bracket_images import face_points
from ego_pattern_recovery import NATIVE_ORDER
from ego_window_recovery import observation_rms
from track_ego_apriltag import STREAMS, matched_frame_indices, project_pose, read_matched_frames


def pose_difference(first, second):
    mm = 1000 * np.linalg.norm(first[:3, 3] - second[:3, 3])
    deg = np.degrees(Rotation.from_matrix(first[:3, :3].T @ second[:3, :3]).magnitude())
    return mm, deg


def predict_pose(poses, times, a, b, index):
    fraction = (times[index] - times[a]) / (times[b] - times[a])
    first, second = poses[a], poses[b]
    angular_step = Rotation.from_matrix(first[:3, :3].T @ second[:3, :3]).as_rotvec()
    result = np.eye(4)
    result[:3, :3] = first[:3, :3] @ Rotation.from_rotvec(fraction * angular_step).as_matrix()
    result[:3, 3] = first[:3, 3] + fraction * (second[:3, 3] - first[:3, 3])
    return result


def turn_candidates(rows, data, excluded):
    times = data["timestamp_us"]
    if len(times) < 5:
        return {}
    steps = np.diff(times)
    if np.any(steps <= 0):
        raise ValueError("Turn verification needs increasing camera timestamps")
    poses = data["T_cam0_global_filtered"]
    visual = np.isin(data["status"], ("measured", "flow_only"))
    tag_count = np.array([int(row.get("n_valid_tags", 0)) for row in rows])
    views = np.array([int(row["n_views"]) for row in rows])
    strong = visual & (views >= 2) & (tag_count >= 2)
    anchors = np.flatnonzero(strong)
    max_step = min(100000, 1.6 * np.median(steps))
    result = {}
    for i in np.flatnonzero(visual & (tag_count == 1)):
        k = anchors.searchsorted(i)
        if k < 2 or k+2 > len(anchors):
            continue
        a, b, c, d = anchors[k-2:k+2]
        if (max(times[i]-times[a], times[d]-times[i]) > 160000
                or max(times[i]-times[b], times[c]-times[i]) > 100000
                or steps[a:d].max() > max_step or not excluded.isdisjoint(range(a, d+1))):
            continue
        guides = [predict_pose(poses, times, a, b, i), predict_pose(poses, times, c, d, i)]
        mm, deg = pose_difference(*guides)
        if mm > 35 or deg > 10:
            continue
        if all(pose_difference(guide, stream[i])[1] >= 25 for guide in guides
               for stream in (poses, data["T_cam0_global_raw"])):
            result[int(i)] = (guides, [int(j) for j in (a, b, c, d)])
    # An isolated ambiguity may have only one flanking velocity estimate. Compare it
    # with a guide spanning the two immediately adjacent multitag exposures.
    for i in np.flatnonzero(visual & (tag_count == 1)):
        if i in result or i < 2 or i+2 >= len(rows):
            continue
        if not (strong[i-1] and strong[i+1]):
            continue
        for j in (i-2, i+2):
            if not strong[j]:
                continue
            indices = sorted([int(j), int(i-1), int(i+1)])
            a, d = indices[0], indices[-1]
            if steps[a:d].max() > max_step or not excluded.isdisjoint(range(a, d+1)):
                continue
            near = i-1 if j < i else i+1
            guides = [predict_pose(poses, times, i-1, i+1, i), predict_pose(poses, times, near, j, i)]
            mm, deg = pose_difference(*guides)
            if mm <= 15 and deg <= 5 and all(pose_difference(g, p[i])[1] >= 25
                    for g in guides for p in (poses, data["T_cam0_global_raw"])):
                result[int(i)] = guides, indices
                break
    return result


def locate_face(image, camera, matcher, tag, points, guides):
    matches = []
    for guide in guides:
        corners = project_pose(camera, guide[:3, :3], guide[:3, 3], points)
        quad = np.float32(corners[NATIVE_ORDER] - .5)
        if not visible_face(quad, image.shape):
            return None
        match = matcher.locate(image, tag, quad, np.zeros(2))
        if match is None:
            return None
        refined, quality = match
        if quality["core"] < .78 or quality["identity_margin"] < .14:
            return None
        matches.append(refined[NATIVE_ORDER] + .5)
    if np.sqrt(np.mean((matches[0] - matches[1])**2)) > .75:
        return None
    return np.mean(matches, axis=0)


def verify_turn(hits, native, original_tag, old, guides, cameras, points, offsets, size, max_error):
    views = sorted({h["camera"] for h in hits})
    tags = sorted({h["tag_id"] for h in hits})
    if len(views) < 2 or len(tags) < 2 or not any(h["tag_id"] == original_tag for h in native):
        return None

    def fit(group):
        seed = multitag_seed(group, cameras, points)
        if seed is None:
            seed = stereo_seed(group, cameras, offsets, size)
        return fit_corners(group, cameras, points, seed) if seed is not None else None

    joint = fit(hits)
    if joint is None:
        return None
    pose, errors = joint
    rms = np.sqrt(np.mean(errors**2))
    if max(errors) > min(1.65, max_error) or rms > min(1.15, max_error):
        return None
    shift_mm, change_deg = pose_difference(pose, old)
    for guide in guides:
        new_mm, new_deg = pose_difference(pose, guide)
        if new_mm > 25. or new_deg > 10.:
            return None
        # A planar ambiguity at the reference tag can flip orientation with little
        # effect on its centre. Require both guides to corroborate a translation
        # change beyond the independent fits' 3 mm tolerance.
        if shift_mm > 3. and pose_difference(old, guide)[0] - new_mm < 3.:
            return None
    if any(observation_rms(pose, h, cameras, points) > min(1.8, max_error) for h in native):
        return None
    # The old branch must fail a second face, not just fit the guide trajectory poorly.
    if not any(h["tag_id"] != original_tag and observation_rms(old, h, cameras, points) > 4. for h in hits):
        return None
    worst = np.zeros(3)
    checks = {}
    for field, values in (("camera", views), ("tag_id", tags)):
        checks[field] = []
        for value in values:
            group = [h for h in hits if h[field] != value]
            if len(group) < 2:
                continue
            subset = fit(group)
            if subset is None:
                return None
            alternative, residuals = subset
            held = [h for h in hits if h[field] == value]
            px = max(observation_rms(alternative, h, cameras, points) for h in held)
            mm, deg = pose_difference(pose, alternative)
            if max(residuals) > min(1.65, max_error) or not np.all(np.asarray([mm, deg, px]) <= [3., 3., min(1.8, max_error)]):
                return None
            worst = np.maximum(worst, [mm, deg, px])
            checks[field].append(value)
        if not checks[field]:
            return None
    return pose, dict(n_views=len(views), source_tag_ids=tags, source_rms=float(rms), holdouts=checks,
                      holdout_mm=float(worst[0]), holdout_deg=float(worst[1]), holdout_px=float(worst[2]),
                      change_deg=float(change_deg))


def refit_turns(rows, data, context, metadata, tracking_dir, layout, all_ids, excluded, sync_us, max_error):
    candidates = turn_candidates(rows, data, excluded)
    if not candidates:
        return {}
    video, cameras, clock = context
    stamps = data["timestamp_us"]
    if not np.array_equal(stamps, clock["cam_0"][:len(stamps)]):
        raise ValueError("Turn verification and image timestamps differ")
    recording = Path(metadata["recording"])
    size, family = metadata["tagsize_m"], metadata["family"]
    matcher = BlurredFaces(family, sorted(all_ids))
    geometry = {variant: face_points(layout, size, variant) for variant in (False, True)}
    indices = sorted(candidates)
    observations = {i: [] for i in indices}
    native = {i: [] for i in indices}
    for name, stream in STREAMS.items():
        camera_indices = matched_frame_indices(stamps[indices], clock[name], sync_us)
        seeds = native_seeds(tracking_dir.parent/"detections", name, camera_indices, clock[name],
                             recording, family, geometry[False][0].keys() | geometry[True][0].keys())
        path = recording / video["files"]["video_" + stream]
        capture = cv2.VideoCapture(str(path))
        try:
            if not capture.isOpened():
                raise OSError(f"Could not open {path}")
            for k, frame in enumerate(read_matched_frames(capture, camera_indices, name)):
                if frame is None:
                    continue
                i = indices[k]
                image = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                _, points = geometry[rows[i].get("layout_variant") == "validated"]
                for tag, xyz in points.items():
                    corners = locate_face(image, cameras[name], matcher, tag, xyz, candidates[i][0])
                    decode = seeds.get(tag, {}).get(k)
                    if decode is not None:
                        native[i].append(dict(camera=name, tag_id=tag, corners=np.asarray(decode)))
                        if corners is None:
                            corners = np.asarray(decode)
                    if corners is not None:
                        observations[i].append(dict(camera=name, tag_id=tag, corners=corners))
        finally:
            capture.release()
    accepted = {}
    for i, (guides, anchors) in candidates.items():
        tags = rows[i]["source_tag_ids"]
        original_tag = int(tags if isinstance(tags, str) else tags[0])
        offsets, points = geometry[rows[i].get("layout_variant") == "validated"]
        solved = verify_turn(observations[i], native[i], original_tag, data["T_cam0_global_raw"][i], guides,
                             cameras, points, offsets, size, max_error)
        if solved is None and len({h["tag_id"] for h in native[i]}) >= 2 and len({h["camera"] for h in native[i]}) >= 2:
            from ego_window_recovery import checking_cameras, matching_profile

            serial = video.get("device", {}).get("serial_number")
            profile = matching_profile(cameras, serial)
            if profile is not None:
                checking = checking_cameras(cameras, profile, serial)
                verified = verify_turn(observations[i], native[i], original_tag, data["T_cam0_global_raw"][i],
                                       guides, checking, points, offsets, size, max_error)
                if verified is not None:
                    check, info = verified
                    full = fit_corners(observations[i], cameras, points, check)
                    decoded = fit_corners(native[i], cameras, points, check)
                    if full is not None and decoded is not None:
                        pose, errors = full
                        mm, deg = pose_difference(pose, decoded[0])
                        rms = float(np.sqrt(np.mean(errors**2)))
                        if (mm <= 3 and deg <= 3 and max(errors) <= min(1.65, max_error) and rms <= min(1.15, max_error)
                                and max(observation_rms(pose, h, cameras, points) for h in native[i]) <= min(1.8, max_error)
                                and all(np.all(np.array(pose_difference(g, pose)) <= [25, 10]) for g in guides)):
                            solved = pose, dict(info, source_rms=rms, calibration_check=True,
                                                native_agreement_mm=mm, native_agreement_deg=deg)
        if solved is not None:
            pose, info = solved
            accepted[i] = pose, dict(info, guide_frames=anchors, previous_source=rows[i].get("pose_source"))
    return accepted

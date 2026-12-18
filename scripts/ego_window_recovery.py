"""Verify a short local rigid-motion model against camera and temporal holdouts."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from ego_blurred_faces import stereo_seed
from track_ego_apriltag import PoseProjectionProblem, matrix, project_pose


def observation_rms(pose, hit, cameras, points):
    pixels = project_pose(cameras[hit["camera"]], pose[:3,:3], pose[:3,3], points[hit["tag_id"]])
    return float(np.sqrt(np.mean((pixels-hit["corners"])**2)))


def model_center(rows, stamps, cameras, points, offsets, size, *, omit_camera=None, omit_center=False):
    mid = len(rows)//2
    views = [[h for h in group if h["camera"] != omit_camera] for group in rows]
    supported = [k for k,v in enumerate(views) if len({h["camera"] for h in v}) >= 2 and not (omit_center and k == mid)]
    if len(supported) < 4 or not any(k < mid for k in supported) or not any(k > mid for k in supported):
        return None
    initial = None
    for k in sorted(supported, key=lambda i: abs(i-mid)):
        initial = stereo_seed(views[k], cameras, offsets, size)
        if initial is not None:
            break
    if initial is None:
        return None
    # Apply a small rotation in a local chart to avoid a discontinuity at 180 degrees.
    rotated = {tag:xyz @ initial[:3,:3].T for tag,xyz in points.items()}
    problems = [PoseProjectionProblem(views[k], cameras, rotated, weighted=False) for k in supported]
    elapsed = np.asarray(stamps, dtype=np.float64) - stamps[mid]
    u = 2 * elapsed[supported] / (elapsed[-1] - elapsed[0])
    basis = np.column_stack((np.ones(len(u)),u,u*u))
    def residual(x):
        states = basis @ x.reshape(3,6)
        return np.concatenate([problem.residual(s) for problem,s in zip(problems,states)])
    def jacobian(x):
        states = basis @ x.reshape(3,6)
        jac = [p.jacobian(s) for p,s in zip(problems,states)]
        return np.vstack([np.hstack([weight*J for weight in b]) for b,J in zip(basis,jac)])
    x0 = np.zeros((3,6))
    x0[0,3:] = initial[:3,3]
    fit = least_squares(residual, x0.ravel(), jac=jacobian, loss="soft_l1", f_scale=.8, max_nfev=35)
    if not fit.success or not np.isfinite(fit.x).all():
        return None
    errors = np.sqrt(np.mean(fit.fun.reshape(-1,8)**2,axis=1))
    if np.sqrt(np.mean(errors**2)) > 1.15 or np.max(errors) > 2.5:
        return None
    rotation = Rotation.from_rotvec(fit.x[:3]).as_matrix() @ initial[:3,:3]
    return matrix(rotation,fit.x[3:6])


def verified_window(rows, stamps, cameras, points, offsets, size, reference, max_error=2.5):
    """Five real image samples, with independent refits excluding a camera or the middle exposure."""
    stamps = np.asarray(stamps)
    if len(rows) != 5 or stamps.shape != (5,) or not np.isfinite(stamps).all() or np.any(stamps[1:] <= stamps[:-1]):
        return None
    rows = [[dict(h,corners=np.asarray(h["corners"])) for h in obs if h["core"] >= .76 and h["margin"] >= .12]
            for obs in rows]
    middle = rows[2]
    views = {h["camera"] for h in middle}
    tags = {h["tag_id"] for h in middle}
    if (len(views) < 3 or len({h["camera"] for h in middle if h["directions"] == 2}) < 2
            or (len(tags) < 2 and tags != {reference})):
        return None
    if any(len({(h["camera"],h["tag_id"]) for h in group}) != len(group) for group in rows):
        return None
    def fit(**omit):
        return model_center(rows, stamps, cameras, points, offsets, size, **omit)

    pose = fit()
    if pose is None:
        return None
    errs = [observation_rms(pose,h,cameras,points) for h in middle]
    rms = float(np.sqrt(np.mean(np.square(errs))))
    if rms > min(1.15,max_error) or max(errs) > min(1.65,max_error):
        return None
    worst = np.zeros(3)
    for held in [None,*sorted(views)]:
        other = fit(omit_center=True) if held is None else fit(omit_camera=held)
        if other is None:
            return None
        mm = 1000*np.linalg.norm(other[:3,3]-pose[:3,3])
        deg = np.degrees(Rotation.from_matrix(other[:3,:3].T @ pose[:3,:3]).magnitude())
        held_hits = [h for h in middle if held is None or h["camera"] == held]
        px = max(observation_rms(other,h,cameras,points) for h in held_hits)
        worst = np.maximum(worst,[mm,deg,px])
        if mm > 3. or deg > 3. or px > min(1.8,max_error):
            return None
    return pose, dict(n_views=len(views),source_tag_ids=sorted(tags),source_rms=rms,
                      holdout_mm=worst[0],holdout_deg=worst[1],holdout_px=worst[2],hits=len(middle))


def camera_signature(cameras):
    """Identify the actual camera model including crop, optics, metric extrinsics and stream order."""
    import hashlib

    rows = []
    for name, cam in sorted(cameras.items()):
        rows.append([name, cam.width, cam.height, *[np.asarray(a).round(10).tolist() for a in
                                                   (cam.K, cam.D, cam.R, cam.t)]])
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def checking_cameras(cameras, profile, serial):
    if (not serial or profile.get("format") != 1 or profile.get("serial") != serial or
            profile.get("camera_signature") != camera_signature(cameras)):
        raise ValueError("The window calibration does not match the recording's device and camera geometry")
    values = np.asarray(profile["parameters"], dtype=float)
    if values.shape != (18,) or not np.isfinite(values).all():
        raise ValueError("Invalid relative camera calibration")
    return relative_cameras(cameras, values)


def matching_profile(cameras, serial, *, layout=False):
    """Select a shipped correction only for its recorded camera rig and optics."""
    if serial:
        directory = Path(__file__).resolve().parents[1] / "calibrations" / "ego_4b"
        signature = camera_signature(cameras)
        # Layout-only profiles have not been qualified for trajectory recovery.
        paths = sorted(directory.glob("*_layout.json")) if layout else []
        for path in paths + sorted(directory.glob("*_window.json")):
            profile = json.loads(path.read_text())
            if profile["serial"] == serial and profile["camera_signature"] == signature:
                return profile
    return None


def relative_cameras(cameras, values):
    from dataclasses import replace
    out = dict(cameras)
    for k, correction in enumerate(values.reshape(3,6), 1):
        c = cameras[f"cam_{k}"]
        rotation = Rotation.from_rotvec(correction[:3]).as_matrix()
        out[c.id] = replace(c, R=rotation@c.R, t=rotation@c.t+correction[3:])
    return out


def verify_bidirectional_faces(rows, cameras, points, offsets, size, reference, max_error):
    """Fit mutually tracked faces and independently check the reference and auxiliary tags."""
    from ego_blurred_faces import fit_corners, verified_pose

    if len({(h["camera"], h["tag_id"]) for h in rows}) != len(rows):
        return None
    qualified = [h for h in rows if h["core"] >= .76 and h["margin"] >= .12]
    strong = [h for h in qualified if h["directions"] == 2]
    other = [h for h in qualified if h["directions"] != 2]
    if not other or len({h["camera"] for h in strong}) < 3:
        return None
    separate = [[h for h in strong if (h["tag_id"] == reference) == is_reference]
                for is_reference in (True, False)]
    if any(len({h["camera"] for h in group}) < 2 for group in separate):
        return None
    checked = verified_pose(strong, cameras, points, offsets, reference, size, max_error)
    if checked is None:
        return None
    pose, audit = checked
    excluded_px = max(observation_rms(pose, h, cameras, points) for h in other)
    decoded_errors = [observation_rms(pose, dict(h, corners=h["decoded_corners"]), cameras, points)
                      for h in rows if "decoded_corners" in h]
    if (not np.isfinite([excluded_px, *decoded_errors]).all()
            or excluded_px > min(max_error, 2.5) or max(decoded_errors, default=0.) > min(max_error, 1.8)):
        return None
    # A single face can fit a wrong depth on a planar pose branch. Each independent
    # fit starts from its own stereo triangulation, without using the joint pose.
    independent = []
    for group in separate:
        seed = stereo_seed(group, cameras, offsets, size)
        fit = fit_corners(group, cameras, points, seed) if seed is not None else None
        if fit is None or max(fit[1]) > min(max_error, 1.65):
            return None
        independent.append(fit[0])
    delta_mm = 1000*np.linalg.norm(independent[0][:3,3]-independent[1][:3,3])
    delta_deg = np.degrees(Rotation.from_matrix(independent[0][:3,:3].T @ independent[1][:3,:3]).magnitude())
    if delta_mm > 3. or delta_deg > 3.:
        return None
    return pose, dict(audit, face_split_mm=float(delta_mm), face_split_deg=float(delta_deg),
                      other_observation_px=excluded_px, decoded_checks=len(decoded_errors)), strong


def verify_anchor(groups, times, cameras, checking, points, offsets, size, ref, max_error, use_window,
                  *, allow_multitag_seed=False):
    from ego_blurred_faces import fit_corners, verified_pose
    middle = groups[len(groups)//2]
    solved = verified_pose(middle, checking, points, offsets, ref, size, max_error,
                           allow_multitag_seed=allow_multitag_seed)
    method = "recording_face_multiview" if checking is cameras else "calibrated_face_multiview"
    if solved is not None and solved[1].get("multitag_seed_used"):
        method = "rigid_face_multiview"
    if solved is None and use_window:
        solved = verified_window(groups, times, checking, points, offsets, size, ref, max_error)
        method = "window_face_multiview"
    hits = [dict(h,corners=np.asarray(h["corners"])) for h in middle if h["core"] >= .76 and h["margin"] >= .12]
    if solved is None:
        fallback = verify_bidirectional_faces(middle, checking, points, offsets, size, ref, max_error)
        if fallback is not None:
            pose, audit, hits = fallback
            solved = pose, audit
            method = "bidirectional_face_multiview"
    if solved is None:
        return None
    checked, audit = solved
    if checking is cameras:
        return checked, dict(audit, method=method, checking_rms=audit["source_rms"], model_shift_mm=0., model_angle_deg=0.)
    # The existing hand/eye registration and neighbouring visual anchors use the recording model.
    # Express each new measurement on that same model, and check its pixels and displacement too.
    if method != "window_face_multiview":
        fit = fit_corners(hits, cameras, points, checked)
        if fit is None:
            return None
        pose, errors = fit
    else:
        qualified = [[dict(h,corners=np.asarray(h["corners"])) for h in group
                      if h["core"] >= .76 and h["margin"] >= .12] for group in groups]
        pose = model_center(qualified, times, cameras, points, offsets, size)
        if pose is None:
            return None
        errors = [observation_rms(pose,h,cameras,points) for h in hits]
    rms = float(np.sqrt(np.mean(np.square(errors))))
    diff_mm = float(1000*np.linalg.norm(pose[:3,3]-checked[:3,3]))
    diff_deg = float(np.degrees(Rotation.from_matrix(pose[:3,:3].T@checked[:3,:3]).magnitude()))
    if (max(errors)>min(1.65,max_error) or rms>min(1.15,max_error) or diff_mm>10. or diff_deg>3.):
        return None
    return pose, dict(audit, method=method, checking_rms=audit["source_rms"], source_rms=rms,
                      model_shift_mm=diff_mm, model_angle_deg=diff_deg)


def verify_face_consensus(rows, cameras, checking, points, offsets, size, ref, max_error):
    """Fit bilateral matches and native decodes, then check the shape of each one-way match."""
    reliable, one_way = [], []
    for hit in rows:
        if hit["core"] < .76 or hit["margin"] < .12:
            continue
        if hit["directions"] == 2 or "decoded_corners" in hit:
            reliable.append(hit)
        else:
            one_way.append(hit)
    if (not one_way or len({h["camera"] for h in reliable}) < 3
            or len({h["tag_id"] for h in reliable}) < 2):
        return None
    solved = verify_anchor([reliable], [0], cameras, checking, points, offsets, size, ref,
                           max_error, False, allow_multitag_seed=True)
    if solved is None:
        return None
    pose, audit = solved
    for hit in rows:
        if "decoded_corners" in hit:
            error = observation_rms(pose, dict(hit, corners=hit["decoded_corners"]), cameras, points)
            if not np.isfinite(error) or error > min(1.8, max_error):
                return None
    max_shape = max_offset = 0.
    for hit in one_way:
        projected = project_pose(cameras[hit["camera"]], pose[:3, :3], pose[:3, 3], points[hit["tag_id"]])
        residual = projected - hit["corners"]
        total = np.sqrt(np.mean(residual**2))
        shape = np.sqrt(np.mean((residual - residual.mean(axis=0))**2))
        if not np.isfinite([total, shape]).all() or total > min(3.5, max_error) or shape > min(1.2, max_error):
            return None
        max_shape = max(max_shape, float(shape))
        max_offset = max(max_offset, float(total))
    return pose, dict(audit, method="face_consensus_multiview", one_way_checks=len(one_way),
                      one_way_shape_px=max_shape, one_way_rms_px=max_offset)


def anchored_face_pose(i, rows, biases, stamps, segments, cameras, points, offsets, size, ref, max_error):
    """Transfer observed corner offsets from both visual endpoints and verify each viewpoint."""
    from ego_blurred_faces import fit_corners, multitag_seed, verified_pose

    qualified = [h for h in rows if h["core"] >= .76 and h["margin"] >= .12]
    corrected, before, after, frames = [], [], [], set()
    for hit in qualified:
        samples = biases.get((hit["camera"], hit["tag_id"]), {})
        left = sorted(k for k in samples if segments[i] == segments[k] and 0 < stamps[i] - stamps[k] <= 500000)[-3:]
        right = sorted(k for k in samples if segments[i] == segments[k] and 0 < stamps[k] - stamps[i] <= 500000)[:3]
        if not left or not right:
            continue
        a, b = left[-1], right[0]
        bias_a, bias_b = [np.median([samples[k] for k in side], axis=0) for side in (left, right)]
        if np.sqrt(np.mean((bias_a - bias_b)**2)) > 1.6:
            continue
        fraction = (stamps[i] - stamps[a]) / (stamps[b] - stamps[a])
        pixels = np.asarray(hit["corners"])
        before.append(dict(hit, corners=pixels - bias_a))
        after.append(dict(hit, corners=pixels - bias_b))
        corrected.append(dict(hit, corners=pixels - ((1-fraction)*bias_a + fraction*bias_b)))
        frames.update(left + right)
    if len({h["camera"] for h in corrected}) < 3 or len({h["tag_id"] for h in corrected}) < 2:
        return None
    checked = verified_pose(corrected, cameras, points, offsets, ref, size, max_error, allow_multitag_seed=True)
    if checked is None:
        return None
    pose, audit = checked
    raw_errors = [observation_rms(pose, h, cameras, points) for h in qualified]
    raw_errors.extend(observation_rms(pose, dict(h, corners=h["decoded_corners"]), cameras, points)
                      for h in rows if "decoded_corners" in h)
    if not np.isfinite(raw_errors).all() or max(raw_errors) > min(2.5, max_error):
        return None
    alternatives = []
    for group in (before, after):
        seed = stereo_seed(group, cameras, offsets, size)
        if seed is None:
            seed = multitag_seed(group, cameras, points)
        fit = None if seed is None else fit_corners(group, cameras, points, seed)
        if fit is None or max(fit[1]) > min(1.65, max_error):
            return None
        alternatives.append(fit[0])
    delta = np.linalg.inv(alternatives[0]) @ alternatives[1]
    mm = 1000 * np.linalg.norm(delta[:3,3])
    deg = np.degrees(Rotation.from_matrix(delta[:3,:3]).magnitude())
    if mm > 2.5 or deg > 2.5:
        return None
    return pose, dict(audit, method="anchored_face_multiview", anchor_frames=sorted(frames),
                      anchor_agreement_mm=mm, anchor_agreement_deg=deg, raw_max_px=max(raw_errors))


def _window_pass(data, context, metadata, tracking_dir, alignment, all_ids, profile, excluded, sync_us, max_error,
                 *, retry=False):
    import cv2
    from ego_blurred_faces import BlurredFaces, collect_view, native_seeds
    from ego_bracket_images import face_points
    from track_ego_apriltag import STREAMS, matched_frame_indices

    recording = Path(metadata["recording"])
    video, cameras, clock = context
    checking = cameras if profile is None else checking_cameras(cameras, profile, video.get("device",{}).get("serial_number"))
    stamps, status = data["timestamp_us"], data["status"]
    if not np.array_equal(stamps, clock["cam_0"][:len(stamps)]):
        raise ValueError("Mismatched window recovery and video timestamps")
    measured = np.flatnonzero(status == "measured")
    if not len(measured):
        return {}
    lost = np.flatnonzero((status=="lost") & (np.arange(len(stamps))>measured[0]))
    wanted = set(lost)-excluded
    if not wanted:
        return {}
    size = metadata["tagsize_m"]
    offsets, points = face_points(alignment,size,validated=True)
    matcher = BlurredFaces(metadata["family"], sorted(all_ids))
    groups, biases = {}, {}
    neighbourhood = {k for i in wanted for k in range(max(0,i-2),min(len(stamps),i+3))}
    for name, stream in STREAMS.items():
        indices = matched_frame_indices(stamps,clock[name],sync_us)
        seeds = native_seeds(tracking_dir.parent/"detections",name,indices,clock[name],recording,metadata["family"],points)
        path = recording/video["files"]["video_"+stream]
        cap = cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened():
                raise OSError(f"Could not open {path}")
            supports = {} if retry else None
            found = collect_view(cameras[name],cap,indices,stamps,status,data["T_cam0_global_raw"],
                                 points,seeds,matcher,anchor_observations=supports)
        finally:
            cap.release()
        if supports and "n_views" in data:
            for k, faces in supports.items():
                if k in excluded or data["n_views"][k] < 2:
                    continue
                pose = data["T_cam0_global_raw"][k]
                for tag, hit in faces.items():
                    if hit["core"] < .78 or hit["margin"] < .14:
                        continue
                    projection = project_pose(cameras[name], pose[:3,:3], pose[:3,3], points[tag])
                    bias = hit["corners"] - projection
                    if np.sqrt(np.mean(bias**2)) <= min(2.5, max_error):
                        biases.setdefault((name, tag), {})[k] = bias
        for k in neighbourhood:
            hits = found.get(k, [])
            for hit in hits:
                decoded = seeds[hit["tag_id"]].get(k)
                if decoded is not None:
                    hit["decoded_corners"] = decoded
            groups.setdefault(k, []).extend(hits)
            # Adjacent real decodes support the temporal fit. Only the original bidirectional
            # matches count towards acceptance of the centre exposure.
            present = {h["tag_id"] for h in hits}
            for tag, frames in seeds.items():
                if tag not in present and k in frames:
                    groups[k].append(dict(camera=name,tag_id=tag,corners=frames[k],decoded_corners=frames[k],core=1.,margin=1.,
                                          directions=0,source="decoded"))
    cadence = np.median(np.diff(stamps))
    steps = np.diff(stamps)
    boundaries = np.r_[True, (steps <= 0) | (steps > min(100000, 1.6*cadence))]
    for k in excluded:
        if 0 <= k < len(stamps):
            boundaries[k] = True
    segments = np.cumsum(boundaries)
    result = {}
    for i in sorted(wanted):
        ids = range(i-2,i+3)
        use_window = (i>=2 and i+2<len(stamps) and excluded.isdisjoint(ids) and
                      np.max(np.diff(stamps[i-2:i+3])) <= min(100000,1.6*cadence))
        groups_here = [groups.get(k,[]) for k in ids] if use_window else [groups.get(i,[])]
        times = stamps[i-2:i+3] if use_window else stamps[i:i+1]
        ref = alignment["reference_tag_id"]
        solution = verify_anchor(groups_here,times,cameras,checking,points,offsets,size,
                                 ref,max_error,use_window,allow_multitag_seed=retry)
        if retry and solution is not None:
            pose = solution[0]
            decoded = [observation_rms(pose, dict(h, corners=h["decoded_corners"]), cameras, points)
                       for h in groups.get(i, []) if "decoded_corners" in h]
            if not np.isfinite(decoded).all() or max(decoded, default=0.) > min(2.5, max_error):
                solution = None
        if solution is None and retry:
            solution = anchored_face_pose(i, groups.get(i, []), biases, stamps, segments, cameras, points,
                                          offsets, size, ref, max_error)
        if solution is None and retry:
            solution = verify_face_consensus(groups.get(i, []), cameras, checking, points, offsets, size, ref,
                                             max_error)
        if solution is not None:
            result[int(i)] = solution
    return result


def recover_windows(data, context, metadata, tracking_dir, alignment, all_ids, profile, excluded, sync_us, max_error):
    """Keep accepted visual poses and retry every estimate from real pixels before interpolating."""
    args = context, metadata, tracking_dir, alignment, all_ids, profile, excluded, sync_us, max_error
    anchors = _window_pass(data, *args)
    status = data["status"].copy()
    raw = data["T_cam0_global_raw"].copy()
    retry = dict(data, status=status, T_cam0_global_raw=raw)
    if "n_views" in data:
        retry["n_views"] = data["n_views"].copy()
    status[status == "interpolated"] = "lost"
    raw[status == "lost"] = np.nan
    for i, (pose, info) in anchors.items():
        status[i], raw[i] = "flow_only", pose
        if "n_views" in retry:
            retry["n_views"][i] = info["n_views"]
    anchors.update(_window_pass(retry, *args, retry=True))
    return anchors

"""Check weak stereo tag offsets against multi-view observations of a private anchor."""

from dataclasses import replace
from itertools import combinations

import numpy as np
from scipy.optimize import least_squares

from ego_window_recovery import checking_cameras, matching_profile
from track_ego_apriltag import PoseProjectionProblem, fit_pose, object_points, project_pose


def exact_views(rows):
    if len({h["camera"] for h in rows}) != len(rows):
        return []
    return [h for h in rows if h["source"] == "decoded" and h["hamming"] == 0]


def parallax_sine(views, cameras):
    rays = []
    for h in views:
        cam = cameras[h["camera"]]
        ray = cam.unproject(np.mean(h["corners"], axis=0)) @ cam.R
        rays.append(ray)
    return max(np.linalg.norm(np.cross(u, v)) for u, v in combinations(rays, 2))


def refine_translation(offset, support, anchors, frames, cameras, size, max_error):
    """Keep the orientation and reference fixed. Only change a weak offset on fresh view evidence."""
    samples = []
    for i in support:
        views = exact_views(frames[i])
        private = exact_views(anchors[i])
        if len(views) >= 2 and len(private) >= 3:
            samples.append((i, views, private, parallax_sine(views, cameras)))
    report = dict(accepted=False, usable_frames=len(samples))
    if len(samples) < 6:
        return offset, dict(report, reason="insufficient_views")

    # For small angles depth uncertainty grows as 1 / sin(angle). Only revisit
    # layouts dominated by poor depth geometry (amplification greater than 8).
    median = float(np.median([s[3] for s in samples]))
    report["median_sin_parallax"] = median
    if median >= 1 / 8:
        return offset, dict(report, reason="wide_baseline")

    # Reserve whole frames with a third view. They do not enter the new fit.
    wide = [i for i, views, _, sine in samples if len(views) >= 3 and sine >= 1 / 8]
    reserved = set(wide[::2] if len(wide) >= 5 else wide)
    # The pair consensus may have rejected precisely the wider baselines
    # that disagree with its depth. Use those images for validation only.
    seen = set(support)
    unused = []
    for i, frame in enumerate(frames):
        if i in seen or len(frame) < 3 or len(anchors[i]) < 3:
            continue
        views, private = exact_views(frame), exact_views(anchors[i])
        if len(views) < 3 or len(private) < 3:
            continue
        sine = parallax_sine(views, cameras)
        if sine >= 1 / 8:
            unused.append((i, views, private, sine))
    for index in np.linspace(0, len(unused) - 1, min(48, len(unused)), dtype=int):
        samples.append(unused[index])
        reserved.add(unused[index][0])
    if len(reserved) < 3:
        return offset, dict(report, reason="insufficient_holdout")
    rig, rows, weights, check = {}, [], [], []
    train_ids, check_ids = [], []
    for i, views, private, sine in samples:
        pose = fit_pose(private, cameras, size, max_error=max_error)
        if pose is None or len(pose["observations"]) < 3:
            continue
        (check_ids if i in reserved else train_ids).append(i)
        for hit in views:
            camera = cameras[hit["camera"]]
            key = (i, camera.id)
            # Express each observing camera relative to the same private tag.
            rig[key] = replace(camera, R=camera.R @ pose["R"], t=camera.R @ pose["t"] + camera.t)
            row = dict(hit, camera=key)
            if i in reserved:
                check.append(row)
            else:
                rows.append(row)
                weights.append(min(1., 8 * sine))
    extra = sorted(set(check_ids) - seen)
    report.update(fit_frames=train_ids, holdout_frames=check_ids, extra_holdout_frames=extra)
    if len(check_ids) < 3 or len(train_ids) < 3:
        return offset, dict(report, reason="insufficient_anchors")

    points = object_points(size) @ offset[:3, :3].T
    problem = PoseProjectionProblem(rows, rig, points)
    weights = np.repeat(weights, 8)
    initial = offset[:3, 3]
    fit = least_squares(lambda x: problem.residual(np.r_[0., 0., 0., x]) * weights, initial,
                        jac=lambda x: problem.jacobian(np.r_[0., 0., 0., x])[:, 3:] * weights[:, None],
                        loss="soft_l1", f_scale=.5, max_nfev=50)
    shift = np.linalg.norm(fit.x - initial)
    if not fit.success or not np.isfinite(shift) or shift > size:
        return offset, dict(report, reason="unstable_fit")
    validation = PoseProjectionProblem(check, rig, points)

    def errors(t):
        residual = validation.residual(np.r_[0., 0., 0., t]).reshape(-1, 8)
        return np.sqrt(np.mean(residual**2, axis=1))

    before, after = errors(initial), errors(fit.x)
    report.update(shift_mm=float(shift * 1000), before_px=float(np.median(before)),
                  after_px=float(np.median(after)), before_p95_px=float(np.percentile(before, 95)),
                  after_p95_px=float(np.percentile(after, 95)))
    if not (report["after_px"] < .8 * report["before_px"]
            and report["after_p95_px"] < min(max_error, report["before_p95_px"])):
        return offset, dict(report, reason="holdout_not_improved")
    # A large change needs additional support outside the initial consensus.
    if shift > size / 2 and (len(extra) < 2 or len(check_ids) < 4 or report["after_p95_px"] > 1.):
        return offset, dict(report, reason="large_shift_unconfirmed")
    result = offset.copy()
    result[:3, 3] = fit.x
    return result, dict(report, accepted=True, reason="verified")


def check_tracking_geometry(original, proposed, check, anchors, frames, cameras, size, max_error):
    """Require agreement under the original projection used for tracking as well."""
    corners = [object_points(size) @ x[:3, :3].T + x[:3, 3] for x in (original, proposed)]
    errors = []
    usable = 0
    for i in check["holdout_frames"]:
        pose = fit_pose(exact_views(anchors[i]), cameras, size, max_error=max_error)
        if pose is None or len(pose["observations"]) < 3:
            continue
        usable += 1
        for hit in exact_views(frames[i]):
            cam = cameras[hit["camera"]]
            errors.append([np.sqrt(np.mean((project_pose(cam, pose["R"], pose["t"], pts) - hit["corners"])**2))
                           for pts in corners])
    check["tracking_check_frames"] = usable
    if usable < 3:
        return False
    median, p95 = np.percentile(errors, [50, 95], axis=0)
    check.update(tracking_median_px=median.tolist(), tracking_p95_px=p95.tolist())
    return median[1] < median[0] and p95[1] < min(max_error, p95[0])


def check_layouts(calibrated, groups, frames, cameras, serial, sizes, max_error, apply):
    """Report proposed reference-frame offsets separately from the active tracking layout."""
    profile = matching_profile(cameras, serial, layout=True)
    if profile is None:
        return {side: dict(reason="no_matching_profile", applied=False) for side in groups}

    checking = checking_cameras(cameras, profile, serial)
    reports = {}
    for side, (identity, _, transforms, evidence) in calibrated.items():
        reference = groups[side][0]
        report = dict(serial=serial, camera_signature=profile["camera_signature"],
                      applied=False, checks={}, T_reference_tag={})
        reports[side] = report
        if reference not in transforms:
            report["reason"] = "missing_reference"
            continue
        inverse = np.linalg.inv(transforms[reference])
        for tag, item in evidence.items():
            if tag == reference or item["method"] != "triangulated":
                continue
            proposed, check = refine_translation(
                transforms[tag], item["inlier_frames"], frames[identity], frames[tag],
                checking, sizes[side], max_error)
            if check["accepted"] and not check_tracking_geometry(
                    transforms[tag], proposed, check, frames[identity], frames[tag], cameras, sizes[side], max_error):
                check.update(accepted=False, reason="tracking_geometry_disagrees")
            report["checks"][str(tag)] = check
            if check["accepted"]:
                check["original_T_reference_tag"] = (inverse @ transforms[tag]).tolist()
                report["T_reference_tag"][str(tag)] = (inverse @ proposed).tolist()
                if apply:
                    transforms[tag] = proposed
                    report["applied"] = True
    return reports

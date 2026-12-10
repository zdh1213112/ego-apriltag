"""Recover a moving rigid body from calibrated label faces tracked from measured poses."""

import cv2
import numpy as np

from ego_motion_recovery import follow_texture, pose_difference, solve
from track_ego_apriltag import project_pose


def face_tracks(images, windows, run, rows, camera, points, sightings, offset, max_error):
    """Carry the projected face along image texture; use several measured anchors on each side."""
    paths = []
    for window, finish in zip(windows, (int(run[-1]), int(run[0]))):
        samples = {i: [] for i in run}
        for frame in window:
            if frame not in images or frame not in sightings:
                continue
            row = rows[frame]
            if (row["status"] != "measured" or row.get("pose_source") not in ("original", "multiview_refit")
                    or row["n_views"] < 3 or row["n_valid_tags"] < 2):
                continue
            native = sightings[frame]
            projected = project_pose(camera, row["R"], row["t"], points)
            if np.sqrt(np.mean((projected - native) ** 2)) > min(2., max_error):
                continue
            start = (native - offset - .5).astype(np.float32)
            if (cv2.contourArea(start, oriented=True) > -155 or np.any(start < 10)
                    or np.any(start > np.array(images[frame].shape[::-1]) - 10)):
                continue
            # LK returns an affine warp of the decoded corners. Apply the same warp to
            # the physical face projected by the independently measured anchor pose.
            weights = np.c_[projected - offset - .5, np.ones(4)] @ np.linalg.pinv(np.c_[start, np.ones(4)])
            tracked = follow_texture(images, frame, start, finish)
            for i in run:
                if i in tracked and len(samples[i]) < 3:
                    raw = tracked[i] + offset + .5
                    samples[i].append((weights @ raw, raw, frame))
            if all(len(group) == 3 for group in samples.values()):
                break
        paths.append(samples)
    found = {}
    for i in run:
        groups = [path[i] for path in paths]
        if any(len(group) < 2 for group in groups):
            continue
        directions = [np.median([item[0] for item in group], axis=0) for group in groups]
        raw = [np.median([item[1] for item in group], axis=0) for group in groups]
        spread = max(np.sqrt(np.mean((item[0] - center) ** 2))
                     for group, center in zip(groups, directions) for item in group)
        if max(spread, np.sqrt(np.mean(np.diff(directions, axis=0) ** 2)),
               np.sqrt(np.mean(np.diff(raw, axis=0) ** 2))) > .85:
            continue
        anchors = [[item[2] for item in group] for group in groups]
        before, after = [np.median([rows[j]["time_s"] for j in frames]) for frames in anchors]
        fraction = (rows[i]["time_s"] - before) / (after - before)
        found[i] = dict(corners=(1 - fraction) * directions[0] + fraction * directions[1],
                        directions=directions, raw=np.mean(raw, axis=0), anchors=anchors, source="forward_flow")
    return found


def verified_relative_fit(observations, cameras, points, size, alignment, max_error, rms_limit):
    """Verify the joint pose and each one-direction estimate with camera and label holdouts."""
    views = {o["camera"] for o in observations}
    tags = {o["tag_id"] for o in observations}
    if (len(views) < 3 or len(tags) < 3
            or len({(o["camera"], o["tag_id"]) for o in observations}) != len(observations)):
        return None
    fits = []
    worst = np.zeros(3)
    for direction in (None, 0, 1):
        rows = (observations if direction is None else
                [dict(o, corners=o["directions"][direction]) for o in observations])
        fit = solve(rows, cameras, points, size, alignment, max_error, False)
        if fit is None or fit["source_rms"] > rms_limit:
            return None
        fits.append(fit)
        for field, values in (("camera", sorted(views)), ("tag_id", sorted(tags))):
            for held in values:
                train = [o for o in rows if o[field] != held]
                if len({o["camera"] for o in train}) < 2 or len({o["tag_id"] for o in train}) < 2:
                    return None
                sub = solve(train, cameras, points, size, alignment, max_error, False)
                if sub is None:
                    return None
                rms = max(np.sqrt(np.mean((project_pose(cameras[o["camera"]], sub["R"], sub["t"],
                                                        points[o["tag_id"]]) - o["corners"]) ** 2))
                          for o in rows if o[field] == held)
                worst = np.maximum(worst, (rms, *pose_difference(fit, sub)))
                if np.any(worst > [min(1.5, max_error), 2., 2.]):
                    return None
    fit = fits[0]
    directional = pose_difference(fits[1], fits[2])
    raw_error = max(np.sqrt(np.mean((project_pose(cameras[o["camera"]], fit["R"], fit["t"], points[o["tag_id"]])
                                     - o["raw"]) ** 2)) for o in observations)
    if max(directional) > 2 or raw_error > max_error:
        return None
    return fit, dict(max_held_out_rms_px=worst[0], max_refit_shift_mm=worst[1], max_refit_rotation_deg=worst[2],
                     directional_mm_deg=directional, max_uncorrected_tag_rms_px=raw_error, rms_px=fit["source_rms"],
                     anchors=[dict(camera=o["camera"], tag=o["tag_id"], frames=o["anchors"]) for o in observations])

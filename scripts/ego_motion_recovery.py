"""Recover bounded motion gaps from physical tag texture tracked from both ends."""

from itertools import chain
import json

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from ego_pattern_recovery import check_held_out_views, pose_guides
from track_ego_apriltag import (
    STREAMS, fit_pose, fit_rigid_detections, matched_frame_indices, project_pose,
    read_matched_frames,
)


def motion_windows(rows, excluded):
    lost = np.flatnonzero([r["status"] == "lost" for r in rows])
    runs = np.split(lost, np.flatnonzero(np.diff(lost) != 1) + 1)
    return [run for run in runs if len(run) and run[0] > 0 and run[-1] + 1 < len(rows)
            and rows[run[0] - 1]["status"] == "measured" and rows[run[-1] + 1]["status"] == "measured"
            and rows[run[-1] + 1]["time_s"] - rows[run[0] - 1]["time_s"] <= .30
            and excluded.isdisjoint(run)]


def after_first_measurement(rows):
    first = next((i for i, row in enumerate(rows) if row["status"] == "measured"), None)
    if first is None:
        return {"first_frame": None, "frames": 0, "lost_frames": 0, "longest_gap_frames": 0, "gaps": []}
    lost = np.array([i for i in range(first, len(rows)) if rows[i]["status"] == "lost"], dtype=int)
    runs = np.split(lost, np.flatnonzero(np.diff(lost) != 1) + 1)
    return {"first_frame": first, "frames": len(rows) - first, "lost_frames": len(lost),
            "longest_gap_frames": max(map(len, runs)), "gaps": [[int(r[0]), int(r[-1])] for r in runs if len(r)]}


def follow_texture(images, start, corners, end):
    """Track a spatially distributed patch on the printed face; fit its affine warp."""
    mask = np.zeros_like(images[start])
    cv2.fillConvexPoly(mask, corners.astype(np.int32), 255)
    features = cv2.goodFeaturesToTrack(images[start], 65, .005, 2, mask=mask, blockSize=3)
    if features is None or len(features) < 7:
        return {}
    seed = np.vstack((features[:, 0], corners)).astype(np.float32)
    previous = seed.copy()
    direction = 1 if end > start else -1
    options = dict(winSize=(15, 15), maxLevel=2, criteria=(3, 30, .005))
    output = {}
    area = abs(cv2.contourArea(corners))
    for i in range(start + direction, end + direction, direction):
        first, second = images[i - direction], images[i]
        current, status, _ = cv2.calcOpticalFlowPyrLK(first, second, previous, None, **options)
        if current is None:
            break
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(second, first, current, None, **options)
        if back is None:
            break
        keep = status.ravel().astype(bool) & reverse.ravel().astype(bool) & (np.linalg.norm(back - previous, axis=1) < .6)
        seed, previous = seed[keep], current[keep]
        if len(seed) < 7:
            break
        affine, inliers = cv2.estimateAffine2D(seed, previous, method=cv2.RANSAC, ransacReprojThreshold=.9,
                                               maxIters=200)
        if affine is None or inliers.sum() < 6 or np.linalg.det(affine[:, :2]) <= 0:
            break
        support = seed[inliers.ravel().astype(bool)]
        if cv2.contourArea(cv2.convexHull(support)) < .32 * area:
            break
        output[i] = corners @ affine[:, :2].T + affine[:, 2]
    return output


def local_corner_offsets(sightings, windows, rows, camera, points, max_error):
    """Estimate systematic corner residuals only on independently decoded boundary frames."""
    offsets = []
    for window in windows:
        residuals = []
        for i in window:
            r = rows[i]
            if (i not in sightings or r["status"] != "measured" or r["n_views"] < 3
                    or r.get("pose_source") not in ("original", "multiview_refit")):
                continue
            delta = sightings[i] - project_pose(camera, r["R"], r["t"], points)
            if np.sqrt(np.mean(delta ** 2)) < min(2., max_error):
                residuals.append(delta)
            if len(residuals) == 8:
                break
        if len(residuals) < 3:
            return None
        center = np.median(residuals, axis=0)
        if np.median(np.sqrt(np.mean((residuals - center) ** 2, axis=(1, 2)))) > .60:
            return None
        offsets.append(center)
    if np.sqrt(np.mean(np.square(offsets[0] - offsets[1]))) > .85:
        return None
    return offsets


def collect_view(run, rows, camera, indices, capture, cache, points, guide, max_error, hits, raw_hits,
                 relative_hits=None):
    low, high = int(run[0]), int(run[-1])
    times = np.array([row["time_s"] for row in rows])
    start = max(0, low - 24, int(np.searchsorted(times, times[low] - .41)))
    end = min(len(rows), high + 25, int(np.searchsorted(times, times[high] + .41, side="right")))
    windows = (range(low - 1, start - 1, -1), range(high + 1, end))
    first, last = max(start, low - 18), min(end - 1, high + 18)
    matched = indices[first:last + 1]
    if np.any(matched < 0) or np.any(np.diff(matched) != 1):
        return
    center = np.concatenate(list(points.values())).mean(0, keepdims=True)
    uv = project_pose(camera, guide[:3, :3], guide[:3, 3], center)[0]
    if not np.isfinite(uv).all():
        return
    dimensions = np.array([camera.width, camera.height])
    size = np.minimum(520, dimensions)
    offset = np.clip(uv.round().astype(int) - size // 2, 0, dimensions - size)
    x, y = offset
    images = {i: cv2.cvtColor(im[y:y + size[1], x:x + size[0]], cv2.COLOR_BGR2GRAY)
              for i, im in enumerate(read_matched_frames(capture, matched, camera.id), first)}
    for tag, frames in cache.items():
        sightings = {}
        for i in chain(*windows):
            j = indices[i]
            if 0 <= j < len(frames) and len(frames[j]) == 1:
                row = frames[j][0]
                if row["hamming"] == 0 and row["margin"] >= 35:
                    sightings[i] = np.asarray(row["corners"])
        if relative_hits is not None:
            from ego_relative_recovery import face_tracks
            tracks = face_tracks(images, windows, run, rows, camera, points[tag], sightings, offset, max_error)
            for i, observation in tracks.items():
                relative_hits[i].append(dict(observation, camera=camera.id, tag_id=tag))
        offsets = local_corner_offsets(sightings, windows, rows, camera, points[tag], max_error)
        if offsets is None:
            continue
        paths = []
        for window, finish in zip(windows, (high, low)):
            tracked = {}
            for i in window:
                if i not in images or i not in sightings:
                    continue
                q = sightings[i].astype(np.float32) - .5 - offset.astype(np.float32)
                if cv2.contourArea(q, oriented=True) > -155 or np.any(q < 10) or np.any(q > size - 10):
                    continue
                for j, corners in follow_texture(images, i, q, finish).items():
                    if low <= j <= high:
                        tracked.setdefault(j, (corners + offset + .5, i))
                if len(tracked) == len(run):
                    break
            paths.append(tracked)
        for i in run:
            if i in paths[0] and i in paths[1]:
                (a, before), (b, after) = (path[i] for path in paths)
                if np.sqrt(np.mean((a - b) ** 2)) <= .85:
                    hits[i].append(dict(camera=camera.id, tag_id=tag, source="forward_flow", corners=(a + b) * .5,
                                        directions=(a, b), anchors=(before, after), offsets=offsets))
                    continue
            for hit in raw_hits.get(i, ()):
                if hit["camera"] == camera.id and hit["tag_id"] == tag and hit["hamming"] == 0:
                    hits[i].append(dict(hit, offsets=offsets))


def pose_difference(a, b):
    return (float(1000 * np.linalg.norm(a["t"] - b["t"])),
            float(np.degrees(Rotation.from_matrix(a["R"].T @ b["R"]).magnitude())))


def solve(observations, cameras, points, size, alignment, max_error, reference_only):
    if reference_only:
        fit = fit_pose(observations, cameras, size, max_error=max_error)
        if fit is not None:
            fit["source_rms"] = fit["rms"]
    else:
        fit = fit_rigid_detections(observations, cameras, points, size, alignment, max_error=max_error)
    if fit is not None and len(fit["observations"]) == len(observations):
        return fit
    return None


def verify_square(fit, observations, cameras, points, size, max_error):
    """Independently triangulate/refit from the other views of the known reference square."""
    worst = np.zeros(3)
    for held in observations:
        subset = [o for o in observations if o is not held]
        check = fit_pose(subset, cameras, size, max_error=max_error)
        if check is None or len(check["observations"]) != len(subset):
            return None
        projected = project_pose(cameras[held["camera"]], check["R"], check["t"], points[held["tag_id"]])
        rms = np.sqrt(np.mean((projected - held["corners"]) ** 2))
        worst = np.maximum(worst, (rms, *pose_difference(fit, check)))
    if np.any(worst > [min(1.5, max_error), 2., 2.]):
        return None
    return dict(max_held_out_rms_px=worst[0], max_refit_shift_mm=worst[1], max_refit_rotation_deg=worst[2])


def verified_fit(hits, cameras, points, size, alignment, max_error, rms_limit, reference_only):
    views = {o["camera"] for o in hits}
    if (len(views) < 3 or len({(o["camera"], o["tag_id"]) for o in hits}) != len(hits)
            or len({o["camera"] for o in hits if "directions" in o}) < (3 if reference_only else 2)):
        return None
    fits = []
    for fraction in (.5, 0., 1.):
        obs = [dict(o, corners=o["corners"] - ((1 - fraction) * o["offsets"][0] + fraction * o["offsets"][1]))
               for o in hits]
        fit = solve(obs, cameras, points, size, alignment, max_error, reference_only)
        if fit is None or fit["source_rms"] > rms_limit:
            return None
        check = (verify_square(fit, obs, cameras, points, size, max_error) if reference_only else
                 check_held_out_views(fit, cameras, points, size, alignment, max_error))
        if check is None:
            return None
        fits.append((fit, check))
    boundary = pose_difference(fits[1][0], fits[2][0])
    if max(boundary) > 2:
        return None
    fit, _ = fits[0]
    estimates = []
    for direction in (0, 1):
        obs = [dict(o, corners=o.get("directions", (o["corners"], o["corners"]))[direction]
                    - np.mean(o["offsets"], axis=0)) for o in hits]
        alternative = solve(obs, cameras, points, size, alignment, max_error, reference_only)
        if alternative is None:
            return None
        estimates.append(alternative)
    directional = pose_difference(*estimates)
    raw_rms = max(np.sqrt(np.mean((project_pose(cameras[o["camera"]], fit["R"], fit["t"], points[o["tag_id"]])
                                  - o["corners"]) ** 2)) for o in hits)
    if max(directional) > 2 or raw_rms > max_error:
        return None
    checks = {key: max(ch[key] for _, ch in fits) for key in fits[0][1]}
    return fit, dict(**checks, boundary_mm_deg=boundary, directional_mm_deg=directional,
                     max_uncorrected_tag_rms_px=float(raw_rms), rms_px=fit["source_rms"],
                     anchors=[dict(camera=o["camera"], tag=o["tag_id"], frames=o["anchors"])
                              for o in hits if "anchors" in o])


def recover_motion_gaps(rows, recording, metadata, cameras, timestamps, points, size, alignment, cache_dir,
                        max_error, max_sync_us, excluded_frames=(), raw_hits=None, *, precision_recovery=False, exposure_recovery=False):
    runs = motion_windows(rows, set(excluded_frames))
    errors = [r["source_rms"] for r in rows if r["status"] == "measured" and r["n_views"] >= 3
              and np.isfinite(r["source_rms"])]
    if not runs or not errors:
        return []
    if not np.array_equal(timestamps["cam_0"][:len(rows)], [r["timestamp_us"] for r in rows]):
        raise ValueError("Motion recovery requires matching reference timestamps")
    limit = min(max_error, float(np.percentile(errors, 95)))
    guides = pose_guides(rows)
    hits = {int(i): [] for run in runs for i in run}
    relative_hits = {i: [] for i in hits} if precision_recovery else None
    for name, stream in STREAMS.items():
        cache = {}
        for tag in points:
            path = cache_dir / f"tag_{tag}" / f"observations_{name}.json"
            data = json.loads(path.read_text())
            if data["config"]["recording"] != str(recording.resolve()) or data["config"]["id"] != tag:
                raise ValueError(f"Mismatched motion recovery detection cache: {path}")
            cache[tag] = data["candidates"]
        indices = matched_frame_indices(timestamps["cam_0"][:len(rows)], timestamps[name], max_sync_us)
        cap = cv2.VideoCapture(str(recording / metadata["files"]["video_" + stream]))
        try:
            for run in runs:
                mid = run[len(run) // 2]
                if mid in guides:
                    collect_view(run, rows, cameras[name], indices, cap, cache, points, guides[mid][0],
                                 max_error, hits, raw_hits or {}, relative_hits)
        finally:
            cap.release()
    report = []
    ref = alignment["reference_tag_id"]
    for i, candidates in hits.items():
        options = []
        if len({v["tag_id"] for v in candidates}) >= 2:
            options.append((candidates, False))
        options.append(([v for v in candidates if v["tag_id"] == ref and "directions" in v], True))
        for obs, reference_only in options:
            accepted = verified_fit(obs, cameras, points, size, alignment, max_error, limit, reference_only)
            if accepted is None:
                continue
            fit, checks = accepted
            ids = sorted({o["tag_id"] for o in obs})
            rows[i].update(R=fit["R"], t=fit["t"], status="flow_only", pose_source="bidirectional_tag_flow",
                           source_rms=fit["source_rms"], source_tag_ids=ids, n_valid_tags=len(ids),
                           n_views=len({o["camera"] for o in obs}))
            report.append(dict(frame=i, tag_ids=ids, rms_limit_px=limit, **checks))
            break
        else:
            if relative_hits is None:
                continue
            from ego_relative_recovery import verified_relative_fit
            obs = relative_hits[i]
            accepted = verified_relative_fit(obs, cameras, points, size, alignment, max_error, limit)
            if accepted is None:
                continue
            fit, checks = accepted
            ids = sorted({o["tag_id"] for o in obs})
            rows[i].update(R=fit["R"], t=fit["t"], status="flow_only", pose_source="relative_tag_flow",
                           source_rms=fit["source_rms"], source_tag_ids=ids, n_valid_tags=len(ids),
                           n_views=len({o["camera"] for o in obs}))
            report.append(dict(frame=i, tag_ids=ids, rms_limit_px=limit, method="relative_tag_flow", **checks))
    if exposure_recovery:
        from ego_exposure_recovery import recover_exposure
        report.extend(recover_exposure(rows, runs, hits, raw_hits or {}, recording, metadata, cameras, timestamps,
                                       cache_dir, points, size, alignment, max_error, limit, max_sync_us, guides))
    return report

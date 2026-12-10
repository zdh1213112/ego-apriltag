"""Verify reference-tag translation and multi-face rotation separately in long exposures."""

import json
from itertools import combinations

import cv2
import numpy as np

from ego_mcap import HEAD_POSITIONS, mcap_reader, recording_parts
from ego_motion_recovery import follow_texture, pose_difference, solve
from track_ego_apriltag import STREAMS, matched_frame_indices, project_pose, read_matched_frames


TILE = np.float32([[7.5, 55.5], [55.5, 55.5], [55.5, 7.5], [7.5, 7.5]])
MASK = np.zeros((64, 64), np.uint8)
MASK[6:58, 6:58] = 255


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def exposures(recording, metadata):
    topics = {f"/camera/head/{HEAD_POSITIONS[stream]}/timing": c for c, stream in STREAMS.items()}
    timing = {c: {} for c in STREAMS}
    if recording.is_file():
        parts = [recording]
    elif str(metadata["files"].get("recording", "")).endswith(".mcap"):
        parts = recording_parts(recording, metadata["files"]["recording"])
    else:
        return timing
    for part in parts:
        with part.open("rb") as stream:
            for schema, channel, _, row in mcap_reader(stream).iter_decoded_messages(topics=list(topics)):
                if schema.name != "xhe.CameraTiming" or not row.HasField("timestamp"):
                    continue
                samples = timing[topics[channel.topic]]
                stamp = row.timestamp.ToMicroseconds()
                samples[stamp] = None if stamp in samples or row.repeated or row.exposure_us <= 0 else (
                    row.trigger_index, row.exposure_us)
    return timing


def projected(fit, observation, cameras, points):
    return project_pose(cameras[observation["camera"]], fit["R"], fit["t"], points[observation["tag_id"]])


def reference_position(hits, cameras, points, size, alignment, max_error, limit):
    """Use the same square fit as motion recovery; independently test its translation."""
    ref = alignment["reference_tag_id"]
    square = [o for o in hits if o["tag_id"] == ref]
    views = {o["camera"] for o in square}
    # This fallback was evaluated for three native reference views and one auxiliary sighting.
    if (len(hits) != 4 or len(square) != 3 or len(views) != 3 or any(o["camera"] not in views or
            "directions" not in o for o in hits)):
        return None
    fits = []
    worst = np.zeros(2)
    for direction, fraction in ((None, .5), (None, 0.), (None, 1.), (0, .5), (1, .5)):
        observations = []
        for o in square:
            corners = o["corners"] if direction is None else o["directions"][direction]
            a, b = o["offsets"]
            observations.append(dict(o, corners=corners - ((1 - fraction)*a + fraction*b)))
        fit = solve(observations, cameras, points, size, alignment, max_error, True)
        if fit is None or fit["source_rms"] > limit:
            return None
        fits.append(fit)
        for j, o in enumerate(observations):
            sub = solve(observations[:j] + observations[j+1:], cameras, points, size, alignment, max_error, True)
            if sub is None:
                return None
            center = np.linalg.norm((projected(sub, o, cameras, points) - o["corners"]).mean(0))
            worst = np.maximum(worst, [center, 1000*np.linalg.norm(sub["t"] - fit["t"])])
    spread = max(1000*np.linalg.norm(a["t"] - b["t"]) for a, b in combinations(fits, 2))
    if np.any(worst > [min(1.5, max_error), 2.]) or spread > 2.:
        return None
    return fits[0]["t"], views, dict(center_holdout_px=worst[0], position_holdout_mm=worst[1],
                                     position_spread_mm=spread)


def pixel_velocity(images, i, quad):
    center = quad.mean(0).astype(int)
    x, y = np.maximum(0, center - 70)
    if any(j not in images for j in (i-1, i, i+1)):
        return None
    patch = images[i][y:y+140, x:x+140]
    mask = np.zeros_like(patch)
    cv2.fillConvexPoly(mask, np.int32(quad - [x, y]), 255)
    features = cv2.goodFeaturesToTrack(patch, 50, .008, 2, mask=mask)
    if features is None or len(features) < 7:
        return None
    motion = []
    for j in (i-1, i+1):
        other = images[j][y:y+140, x:x+140]
        args = dict(winSize=(15, 15), maxLevel=2)
        nxt, ok, _ = cv2.calcOpticalFlowPyrLK(patch, other, features, None, **args)
        if nxt is None:
            return None
        back, rev, _ = cv2.calcOpticalFlowPyrLK(other, patch, nxt, None, **args)
        if back is None:
            return None
        keep = ok.ravel().astype(bool) & rev.ravel().astype(bool) & (np.linalg.norm((back-features)[:, 0], axis=1) < .6)
        if keep.sum() < 6:
            return None
        motion.append(np.median((nxt-features)[keep, 0], axis=0))
    velocity = (motion[1] - motion[0]) * .5
    return velocity if np.linalg.norm(velocity) <= 30 else None


def face_tile(image, quad, displacement):
    H = cv2.getPerspectiveTransform(TILE, np.float32(quad))
    tile = cv2.warpPerspective(image, H, (64, 64), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    center = quad.mean(0)
    pair = cv2.perspectiveTransform(np.float32([[center, center+displacement]]), np.linalg.inv(H))[0]
    return H, tile, pair[1] - pair[0]


def smear(tile, displacement):
    if np.linalg.norm(displacement) < .5:
        return tile
    samples = [cv2.warpAffine(tile, np.c_[np.eye(2), displacement*f], (64, 64), borderMode=cv2.BORDER_REPLICATE)
               for f in np.linspace(-.5, .5, 9)]
    return np.rint(np.mean(samples, axis=0)).astype(np.uint8)


def register(anchor, target, q0, q1, v0, v1):
    """Cross-blur real face patches to match their exposures, then check the inverse image warp."""
    try:
        H0, a, d0 = face_tile(anchor, q0, v0)
        H1, b, d1 = face_tile(target, q1, v1)
        a, b = smear(a, d1), smear(b, d0)
        warps = []
        for source, dest in ((a, b), (b, a)):
            score, warp = cv2.findTransformECC(source, dest, np.eye(3, dtype=np.float32),
                                               cv2.MOTION_HOMOGRAPHY, (3, 32, .00015), MASK, 5)
            if not np.isfinite(score) or score < .78 or not np.isfinite(warp).all():
                return None
            warps.append(warp)
        q = cv2.perspectiveTransform(TILE[:, None], H1 @ warps[0])[:, 0]
        back = cv2.perspectiveTransform(TILE[:, None], H0 @ warps[1] @ warps[0])[:, 0]
    except (cv2.error, np.linalg.LinAlgError):
        return None
    if not cv2.isContourConvex(q) or rms(back-q0) > .6 or np.max(np.linalg.norm(q-q1, axis=1)) > 3.5:
        return None
    return q


def checked_face_fit(obs, cameras, points, size, alignment, max_error, limit):
    fit = solve(obs, cameras, points, size, alignment, max_error, False)
    if fit is None or fit["source_rms"] > limit:
        return None
    worst = np.zeros(3)
    for field in ("camera", "tag_id"):
        for value in sorted({o[field] for o in obs}):
            kept = [o for o in obs if o[field] != value]
            if len({o["camera"] for o in kept}) < 2 or len({o["tag_id"] for o in kept}) < 2:
                return None
            sub = solve(kept, cameras, points, size, alignment, max_error, False)
            if sub is None:
                return None
            held = max(rms(projected(sub, o, cameras, points) - o["corners"]) for o in obs if o[field] == value)
            worst = np.maximum(worst, [held, *pose_difference(fit, sub)])
            if np.any(worst > [min(max_error, 1.5), 2., 2.]):
                return None
    return fit, worst


def certified_pose(groups, position, direct, cameras, points, size, alignment, max_error, limit):
    t, views, diagnostics = position
    ref = alignment["reference_tag_id"]
    if ({o["camera"] for o in direct if o["tag_id"] == ref} != views or
            len({(o["camera"], o["tag_id"]) for o in direct}) != len(direct)):
        return None
    pairs = {}
    for obs in groups:
        if (len({(o["camera"], o["tag_id"]) for o in obs}) != len(obs) or
                {o["camera"] for o in obs} != views or len({o["tag_id"] for o in obs}) < 3):
            return None
        for o in obs:
            pairs.setdefault((o["camera"], o["tag_id"]), []).append(o)
    joint = [dict(g[0], corners=np.mean([o["corners"] for o in g], axis=0)) for _, g in sorted(pairs.items())]
    checked = [checked_face_fit(obs, cameras, points, size, alignment, max_error, limit) for obs in (*groups, joint)]
    if any(item is None for item in checked):
        return None
    before, after, fit = [item[0] for item in checked]
    spread = pose_difference(before, after)
    if max(spread) > 2. or np.linalg.norm(t - fit["t"])*1000 > 2.:
        return None
    result = dict(fit, t=t)
    all_obs = groups[0] + groups[1]
    cross = max(rms(projected(f, o, cameras, points) - o["corners"]) for f in (before, after, result) for o in all_obs)
    raw = max(rms(projected(f, o, cameras, points) - o["raw"]) for f in (before, after, result) for o in all_obs)
    decoded = max(rms(projected(result, o, cameras, points) - o["corners"]) for o in direct)
    actual_rms = rms(np.stack([projected(result, o, cameras, points) - o["corners"] for o in joint]))
    if cross > min(1.5, max_error) or max(raw, decoded) > max_error or actual_rms > limit:
        return None
    worst = np.max([item[1] for item in checked], axis=0)
    result["source_rms"] = actual_rms
    return result, dict(**diagnostics, directional_mm_deg=spread, max_held_out_rms_px=worst[0],
                        max_refit_shift_mm=worst[1], max_refit_rotation_deg=worst[2], cross_rms_px=cross,
                        max_uncorrected_tag_rms_px=raw, decoded_rms_px=decoded, rms_px=actual_rms,
                        anchors=[[dict(camera=o["camera"], tag=o["tag_id"], frames=o["anchors"]) for o in obs]
                                 for obs in groups])


def collect_faces(run, targets, rows, camera, indices, stamps, timing, capture, cache, points, guide,
                  direct, groups, max_error):
    lo, hi = int(run[0]), int(run[-1])
    first, last = max(0, lo-24), min(len(rows)-1, hi+24)
    outer = range(max(0, first-1), min(len(rows), last+2))
    matched = indices[outer.start:outer.stop]
    if np.any(matched < 0) or np.any(np.diff(matched) != 1):
        return
    times = stamps[matched]
    info = [timing.get(int(t)) for t in times]
    if any(v is None for v in info) or np.any(np.diff([v[0] for v in info]) != 1):
        return
    period = np.median(np.diff(times))
    fractions = {j: v[1]/period for j, v in zip(outer, info)}
    if not all(.9 <= f <= 1. for f in fractions.values()):
        return
    center = np.concatenate(list(points.values())).mean(0, keepdims=True)
    uv = project_pose(camera, guide[:3,:3], guide[:3,3], center)[0]
    if not np.isfinite(uv).all():
        return
    dims = np.array([camera.width, camera.height])
    size = np.minimum(520, dims)
    offset = np.clip(np.rint(uv).astype(int) - size//2, 0, dims-size)
    x, y = offset
    images = {j: cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for j, im in zip(outer, read_matched_frames(capture, matched, camera.id))}
    crops = {j: im[y:y+size[1], x:x+size[0]] for j, im in images.items()}
    velocities = {}

    def displacement(j, q):
        key = (j, tuple(np.rint(q.mean(0)).astype(int)))
        if key not in velocities:
            velocities[key] = pixel_velocity(images, j, q)
        velocity = velocities[key]
        return None if velocity is None else velocity*fractions[j]

    for tag, detections in cache.items():
        for side, (window, finish) in enumerate(((range(lo-1, first-1, -1), hi), (range(hi+1, last+1), lo))):
            samples = {i: [] for i in targets}
            attempts = dict.fromkeys(targets, 0)
            for anchor in window:
                row = rows[anchor]
                candidates = detections[indices[anchor]]
                if (row["status"] != "measured" or row["pose_source"] not in ("original", "multiview_refit")
                        or row["n_views"] < 3 or row["n_valid_tags"] < 2 or len(candidates) != 1
                        or candidates[0]["hamming"] != 0 or candidates[0]["margin"] < 35
                        or min(abs(row["time_s"] - rows[j]["time_s"]) for j in (lo, hi)) > .41):
                    continue
                native = np.asarray(candidates[0]["corners"])
                physical = project_pose(camera, row["R"], row["t"], points[tag])
                q0 = native-.5
                local = np.float32(q0-offset)
                if (rms(physical-native) > min(2., max_error) or cv2.contourArea(local, oriented=True) > -155
                        or np.any(local < 10) or np.any(local > size-10)):
                    continue
                path = follow_texture(crops, anchor, local, finish)
                for i in targets:
                    if i not in path or attempts[i] >= 6 or len(samples[i]) >= 3:
                        continue
                    attempts[i] += 1
                    q1 = path[i] + offset
                    v0, v1 = displacement(anchor, q0), displacement(i, q1)
                    if v0 is None or v1 is None:
                        continue
                    q = register(images[anchor], images[i], q0, q1, v0, v1)
                    if q is None:
                        continue
                    native_target = q+.5
                    warp = cv2.getPerspectiveTransform(np.float32(native), np.float32(native_target))
                    face = cv2.perspectiveTransform(physical[None], warp)[0]
                    samples[i].append((face, native_target, anchor))
                if all(attempts[i] >= 6 or len(samples[i]) >= 3 for i in targets):
                    break
            for i, arr in samples.items():
                if len(arr) < 2:
                    continue
                qs, ns, anchors = zip(*arr)
                q, n = np.median(qs, axis=0), np.median(ns, axis=0)
                ds = [o for o in direct[i] if o["camera"] == camera.id and o["tag_id"] == tag]
                if max(rms(v-q) for v in qs) > .85 or len(ds) > 1 or (ds and rms(ds[0]["corners"]-n) > 1.5):
                    continue
                groups[i][side].append(dict(camera=camera.id, tag_id=tag, corners=q, raw=n, anchors=list(anchors),
                                            source="forward_flow"))


def recover_exposure(rows, runs, hits, direct, recording, metadata, cameras, timestamps, cache_dir, points,
                     size, alignment, max_error, limit, max_sync_us, guides):
    positions = {}
    for i, observations in hits.items():
        if rows[i]["status"] == "lost":
            position = reference_position(observations, cameras, points, size, alignment, max_error, limit)
            if position is not None:
                positions[i] = position
    if not positions:
        return []
    raw = {i: [o for o in direct.get(i, ()) if o["hamming"] == 0] for i in positions}
    groups = {i: ([], []) for i in positions}
    timing = exposures(recording, metadata)
    for c, stream in STREAMS.items():
        if not timing[c] or not any(c in p[1] for p in positions.values()):
            continue
        indices = matched_frame_indices(timestamps["cam_0"][:len(rows)], timestamps[c], max_sync_us)
        cache = {k: json.loads((cache_dir/f"tag_{k}"/f"observations_{c}.json").read_text())["candidates"] for k in points}
        cap = cv2.VideoCapture(str(recording / metadata["files"]["video_"+stream]))
        try:
            for run in runs:
                targets = [int(i) for i in run if i in positions and c in positions[i][1]]
                mid = run[len(run)//2]
                if targets and mid in guides:
                    collect_faces(run, targets, rows, cameras[c], indices, timestamps[c], timing[c], cap, cache, points,
                                  guides[mid][0], raw, groups, max_error)
        finally:
            cap.release()
    report = []
    for i, position in positions.items():
        accepted = certified_pose(groups[i], position, raw[i], cameras, points, size, alignment, max_error, limit)
        if accepted is None:
            continue
        fit, checks = accepted
        ids = sorted({o["tag_id"] for obs in groups[i] for o in obs})
        rows[i].update(R=fit["R"], t=fit["t"], status="flow_only", pose_source="exposure_tag_flow",
                       source_rms=fit["source_rms"], source_tag_ids=ids, n_valid_tags=len(ids), n_views=len(position[1]))
        report.append(dict(frame=i, tag_ids=ids, method="exposure_tag_flow", rms_limit_px=limit, **checks))
    return report

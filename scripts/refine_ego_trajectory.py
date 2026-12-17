#!/usr/bin/env python3
"""Fill bounded gaps in exported gripper poses and optionally sample at a calibrated time."""
import argparse
import csv
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation


VISUAL = ("measured", "flow_only")


def bridge_gaps(t, status, poses, max_frames, excluded=()):
    """Fit a two-sided Hermite curve only where independent endpoint motion agrees."""
    result = {}
    supported = np.flatnonzero(np.isin(status, VISUAL))
    blocked = set(excluded)
    if len(supported) < 4 or not max_frames:
        return result
    cadence = np.median(np.diff(t))
    for k in np.flatnonzero(np.diff(supported) > 1):
        a, b = supported[k:k+2]
        gap = np.arange(a + 1, b)
        lost = gap[status[gap] == "lost"]
        span = t[b] - t[a]
        if (not len(lost) or len(gap) > max_frames or span > .36 or not blocked.isdisjoint(gap)
                or np.max(np.diff(t[a:b+1])) > 1.6 * cadence):
            continue
        left = supported[max(0, k-3):k+1]
        right = supported[k+1:k+5]
        # Keep nearby original observations. An adjacent hole cannot supply a velocity.
        left = left[(t[a] - t[left]) <= min(.15, 4.2*cadence)]
        right = right[(t[right] - t[b]) <= min(.15, 4.2*cadence)]
        if len(left) < 2 or len(right) < 2:
            continue
        if max(t[a] - t[left[-2]], t[right[1]] - t[b]) > 2.2 * cadence:
            continue
        ids = np.r_[left, right]
        origin = poses[a]
        delta_R = Rotation.from_matrix(origin[:3, :3].T @ poses[ids, :3, :3]).as_rotvec()
        if np.max(np.linalg.norm(delta_R, axis=1)) > 1.4:
            continue
        values = np.column_stack((poses[ids, :3, 3] - origin[:3, 3], delta_R))
        def endpoint(indices, samples, endpoint_index, end_value):
            x = t[indices] - t[endpoint_index]
            y = samples - end_value
            # Anchored least squares suppresses the noise of a two-frame finite difference.
            slope = (x @ y) / (x @ x)
            resid = y - x[:, None] * slope
            return slope, np.max(np.linalg.norm(resid[:, :3], axis=1)), np.max(np.linalg.norm(resid[:, 3:], axis=1))
        end = values[len(left)]
        v0, p0, r0 = endpoint(left, values[:len(left)], a, values[len(left)-1])
        v1, p1, r1 = endpoint(right, values[len(left):], b, end)
        u = ((t[lost] - t[a])/span)[:, None]
        linear = u*end
        curved = (3*u**2 - 2*u**3)*end + span*((u-2*u**2+u**3)*v0 + (u**3-u**2)*v1)
        # Midpoint disagreement exposes abrupt stops, reversals and inconsistent anchors.
        slopes = span*np.stack((v0, v1))
        disagreement = np.maximum(np.abs(slopes[0] - end), np.abs(slopes[1] - end))
        if (max(p0, p1) > .006 or max(r0, r1) > np.deg2rad(3)
                or np.linalg.norm(disagreement[:3])*.25 > .007
                or np.linalg.norm(disagreement[3:])*.25 > np.deg2rad(3.5)
                or np.max(np.linalg.norm(curved[:, :3]-linear[:, :3], axis=1)) > .006):
            continue
        for i, value in zip(lost, curved):
            T = np.eye(4)
            T[:3, 3] = origin[:3, 3] + value[:3]
            T[:3, :3] = origin[:3, :3] @ Rotation.from_rotvec(value[3:]).as_matrix()
            result[int(i)] = (T, int(a), int(b))
    return result


def sample_nominal(t, status, poses, exposure_offset_s):
    """Evaluate at the nominal timestamp, preserving holes and recording both source frames."""
    n = len(t)
    out = np.full_like(poses, np.nan)
    parents = np.full((n, 2), -1, dtype=int)
    weight = np.full(n, np.nan)
    if not n:
        return out, parents, weight
    images = t + exposure_offset_s
    cadence = np.median(np.diff(t)) if n > 1 else 0.
    for i in np.flatnonzero(status != "lost"):
        b = np.searchsorted(images, t[i])
        if b < n and abs(t[i] - images[b]) < 1.e-9:
            if status[b] != "lost" and np.all(status[min(b,i):max(b,i)+1] != "lost"):
                out[i], parents[i], weight[i] = poses[b], (b, b), 0.
            continue
        a = b - 1
        if a < 0 or b >= n:
            continue
        span = t[b] - t[a]
        interval = slice(min(i, a), max(i, b)+1)
        if np.any(status[interval] == "lost") or np.max(np.diff(t[interval])) > 1.6*cadence:
            continue
        w = (t[i] - images[a])/span
        delta = Rotation.from_matrix(poses[a, :3, :3].T @ poses[b, :3, :3]).as_rotvec()
        out[i] = np.eye(4)
        out[i, :3, 3] = (1-w)*poses[a, :3, 3] + w*poses[b, :3, 3]
        out[i, :3, :3] = poses[a, :3, :3] @ Rotation.from_rotvec(w*delta).as_matrix()
        parents[i], weight[i] = (a, b), w
    return out, parents, weight


def write_nominal(dest, data, t, offset):
    poses, parents, w = sample_nominal(t, data["status"], data["T_cam0_global_filtered"], offset*.001)
    valid = parents[:, 0] >= 0
    status = np.full(len(t), "lost", dtype="U16")
    status[valid] = np.where(np.any(data["status"][parents[valid]] == "interpolated", axis=1),
                             "interpolated", "visual_bracket")
    np.savez_compressed(dest/"nominal_poses.npz", timestamp_us=data["timestamp_us"], T_cam0_global=poses,
                        status=status, bracket_frames=parents, fraction=w, exposure_offset_ms=offset)
    with (dest/"nominal_poses.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame", "timestamp_us", "status", "from_frame", "to_frame", "fraction",
                         "t_m_x", "t_m_y", "t_m_z", "q_x", "q_y", "q_z", "q_w"])
        previous = None
        for i, T in enumerate(poses):
            values = [""]*7
            if valid[i]:
                q = Rotation.from_matrix(T[:3,:3]).as_quat()
                if previous is not None and q @ previous < 0:
                    q = -q
                previous = q
                values = [*T[:3,3], *q]
            writer.writerow([i, data["timestamp_us"][i], status[i], *parents[i], w[i] if valid[i] else "", *values])
    return int(valid.sum())


def bracket_estimates(data, t, max_frames, excluded, tracking, image_context, layout, all_ids):
    """Require a bounded interpolation on both pose streams, or a check in the current images."""
    raw = bridge_gaps(t, data["status"], data["T_cam0_global_raw"], max_frames, excluded)
    filtered = bridge_gaps(t, data["status"], data["T_cam0_global_filtered"], max_frames, excluded)
    evidence = {}
    if image_context is not None and max_frames:
        from ego_bracket_images import image_bridges
        checked, evidence = image_bridges(data, t, max_frames, excluded, tracking, Path(tracking["recording"]),
                                         image_context, layout, tracking["tagsize_m"], all_ids)
        raw.update(checked)
        filtered.update(checked)
    return {i: (raw[i], filtered[i]) for i in sorted(raw.keys() & filtered.keys())}, evidence


def apply_turn_refits(rows, data, context, tracking, tracking_dir, layout, all_ids, excluded, sync_us, max_error):
    from ego_turn_refit import refit_turns

    updates = refit_turns(rows, data, context, tracking, tracking_dir, layout, all_ids, excluded, sync_us, max_error)
    for i, (pose, info) in updates.items():
        row = rows[i]
        tags = info["source_tag_ids"]
        row.update(pose_source="multiview_turn_refit", n_valid_tags=len(tags), n_views=info["n_views"])
        if "raw_q_w" in row:
            row.update(source_tag_ids=";".join(map(str, tags)), source_rms_px=info["source_rms"])
            data["source_mask"][i] = np.isin(data["tag_ids"], tags)
            previous = np.flatnonzero(data["status"][:i] != "lost")
            for stream in ("raw", "filtered"):
                store_pose(data, rows, i, stream, pose, previous[-1] if len(previous) else None)
        else:
            row.update(source_tag_ids=tags, source_rms=info["source_rms"], R=pose[:3,:3], t=pose[:3,3],
                       filtered_R=pose[:3,:3], filtered_t=pose[:3,3])
            data["T_cam0_global_raw"][i] = data["T_cam0_global_filtered"][i] = pose
    return {i: info for i, (_, info) in updates.items()}


def apply_texture_tracks(rows, data, context, tracking, tracking_dir, layout, excluded, sync_us, max_error, all_ids,
                         *, adaptive=False, expanded=False):
    from ego_texture_recovery import recover_texture

    updates = recover_texture(rows, data, context, tracking, tracking_dir, layout, excluded, sync_us, max_error, all_ids,
                              adaptive=adaptive, expanded=expanded)
    for i, (poses, info) in updates.items():
        tags = info["source_tag_ids"]
        row = rows[i]
        rms = info["source_rms"] if info["source_rms"] is not None else np.nan
        if "layout_variant" in row and info.get("validated_layout"):
            row["layout_variant"] = "validated"
            if "validated_layout" in data:
                data["validated_layout"][i] = True
        row.update(pose_source=info.get("method", "multiview_texture_flow"), n_views=info["n_views"], n_valid_tags=len(tags))
        if not info["orientation_only"] and (not adaptive or row["status"] not in VISUAL):
            row["status"] = data["status"][i] = "flow_only"
        if "raw_q_w" in row:
            row.update(source_tag_ids=";".join(map(str, tags)), source_rms_px=rms)
            data["source_mask"][i] = np.isin(data["tag_ids"], tags)
            previous = np.flatnonzero(data["status"][:i] != "lost")
            for stream, pose in poses.items():
                store_pose(data, rows, i, stream, pose, previous[-1] if len(previous) else None)
        else:
            raw, filtered = poses["raw"], poses["filtered"]
            row.update(source_tag_ids=tags, source_rms=rms, R=raw[:3,:3], t=raw[:3,3],
                       filtered_R=filtered[:3,:3], filtered_t=filtered[:3,3])
            for stream, pose in poses.items():
                data["T_cam0_global_" + stream][i] = pose
        if "n_views" in data:
            data["n_views"][i] = info["n_views"]
    return {i: info for i, (_, info) in updates.items()}


def apply_bracketed_depth(rows, data, cameras, tracking_dir, layout, size, sync_us, max_error, excluded):
    from ego_bracket_images import refine_bracketed_depth

    updates = refine_bracketed_depth(rows, data, cameras, tracking_dir, layout, size, sync_us, max_error, excluded)
    for i, (position, _) in updates.items():
        data["T_cam0_global_filtered"][i, :3, 3] = position
        if "filtered_t_m_x" in rows[i]:
            rows[i].update({f"filtered_t_m_{axis}": value for axis, value in zip("xyz", position)})
        else:
            rows[i]["filtered_t"] = position
    return {i: info for i, (_, info) in updates.items()}


def rejected_gap_guides(data, t, retry, excluded):
    """Build search guides only from nearby multiview anchors on both sides."""
    guides = {}
    status = data["status"]
    raw, filtered = (data["T_cam0_global_" + stream] for stream in ("raw", "filtered"))
    views = data["n_views"]
    multiview = np.isin(status, VISUAL) & (views >= 2)
    lost = np.flatnonzero(status == "lost")
    limit = 3
    for gap in np.split(lost, np.flatnonzero(np.diff(lost) > 1) + 1):
        if not len(gap) or len(gap) > limit or retry.isdisjoint(gap) or not excluded.isdisjoint(gap):
            continue
        a, b = int(gap[0])-1, int(gap[-1])+1
        if a < 1 or b >= len(t)-1:
            continue
        # A directly adjacent single-camera flip may be hiding the real anchor.
        weak = [i for i in (a, b) if status[i] in VISUAL and views[i] == 1]
        left, right = a-(a in weak), b+(b in weak)
        if (left < 1 or right >= len(t)-1 or right-left-1 > limit or t[right]-t[left] > .15
                or not multiview[[left-1, left, right, right+1]].all()
                or not excluded.isdisjoint(range(left, right+1))):
            continue
        start, stop = max(0, left-3), min(len(t), right+4)
        local = slice(start, stop)
        context_status = status[local].copy()
        context_status[np.asarray(weak, dtype=int)-start] = "lost"
        first = bridge_gaps(t[local], context_status, raw[local], limit)
        second = bridge_gaps(t[local], context_status, filtered[local], limit)
        window = range(left+1, right)
        if not all(i-start in first and i-start in second for i in window):
            continue
        # Keep existing observations unless both pose streams show a large rotation conflict.
        if any(any(Rotation.from_matrix(P[i, :3, :3].T @ predictions[i-start][0][:3, :3]).magnitude()
                   <= np.deg2rad(30) for P, predictions in ((raw, first), (filtered, second))) for i in weak):
            continue
        for i in window:
            if i in retry or i in weak:
                guides[i] = (second[i-start][0], left, right)
    return guides


def retry_rejected_gaps(rows, data, t, tracking, layout, context, all_ids, retry, excluded, max_frames):
    from ego_bracket_images import image_bridges, reread_short_gaps

    guides = rejected_gap_guides(data, t, retry, excluded - retry)
    if not guides:
        return {}, {}
    recording = Path(tracking["recording"])
    visual = reread_short_gaps(rows, {i: [guide[0]] for i, guide in guides.items()}, context, recording, layout,
                               tracking["tagsize_m"], tracking["family"], all_ids, tracking["max_sync_us"],
                               tracking["max_reprojection"])
    for i, (pose, audit) in visual.items():
        tags = audit["source_tag_ids"]
        audit["guide_frames"] = list(guides[i][1:])
        audit["replaced_single_view"] = rows[i]["status"] != "lost"
        rows[i].update(status="flow_only", pose_source="short_gap_stereo_reread", source_tag_ids=tags,
                       n_valid_tags=len(tags), n_views=audit["n_views"], source_rms=audit["source_rms"],
                       R=pose[:3, :3], t=pose[:3, 3], filtered_R=pose[:3, :3], filtered_t=pose[:3, 3])

    # An estimate may fill a rejected measurement only when the current images
    # corroborate it. A measured endpoint is never replaced by interpolation.
    pending = {i for i, (_, left, right) in guides.items() if i not in visual and i in retry
               and np.all(data["status"][left+1:right] == "lost")}
    if not pending or not max_frames:
        return visual, {}
    checked, evidence = image_bridges(data, t, max_frames, set(range(len(t))) - pending,
                                      tracking, recording, context, layout, tracking["tagsize_m"], all_ids)
    accepted = {}
    for i, (pose, a, b) in checked.items():
        guide, left, right = guides[i]
        if ((a, b) == (left, right) and np.linalg.norm(pose[:3, 3]-guide[:3, 3]) <= .002
                and Rotation.from_matrix(pose[:3, :3].T @ guide[:3, :3]).magnitude() <= np.deg2rad(2)):
            accepted[i] = (pose, a, b), evidence[i]
    return visual, accepted


def refine_recovered_rows(rows, tracking_dir, tracking, layout, context, all_ids, excluded, *,
                          max_frames, sync_us, max_error, no_filter, retry_rejected=(), adaptive_flow=False):
    """Finish the normal recovery in memory before exporting plots, tracks and counters."""
    from ego_bracket_images import face_points, refine_monocular_depth
    from ego_window_recovery import matching_profile, recover_windows
    from track_ego_apriltag import matrix

    metadata, cameras, clock = context
    profile = matching_profile(cameras, metadata.get("device", {}).get("serial_number"))
    audit = dict(window_geometry="matched_profile" if profile else "recording", window_calibration=profile,
                 visual_anchors={}, interpolation_brackets={}, image_checks={}, monocular_depth={}, bracketed_monocular_depth={}, turn_refits={}, texture_tracks={})
    first = next((i for i, row in enumerate(rows) if row["status"] == "measured"), None)
    if first is None or not layout["identity_confirmed"] or not layout["reference_available"]:
        return audit
    excluded = set(excluded).union(range(first))
    stamps = np.array([row["timestamp_us"] for row in rows], dtype=np.int64)
    if not np.array_equal(stamps, clock["cam_0"][:len(rows)]):
        raise ValueError("Recording and recovery timestamps differ")
    t = (stamps-stamps[0]) * 1.e-6
    status = np.array([row["status"] for row in rows], dtype="U16")
    raw = np.full((len(rows), 4, 4), np.nan)
    filtered = raw.copy()
    for i in np.flatnonzero(status != "lost"):
        raw[i] = matrix(rows[i]["R"], rows[i]["t"])
        filtered[i] = matrix(rows[i]["filtered_R"], rows[i]["filtered_t"])
    data = dict(timestamp_us=stamps, status=status, T_cam0_global_raw=raw, T_cam0_global_filtered=filtered,
                n_views=np.array([row["n_views"] for row in rows]))
    if not no_filter:
        _, points = face_points(layout, tracking["tagsize_m"])
        depth = refine_monocular_depth(rows, filtered, t, tracking_dir, cameras, points, sync_us, excluded)
        for i, (pos, info) in depth.items():
            if info["rms_px"] <= max_error:
                filtered[i, :3, 3] = pos
                rows[i]["filtered_t"] = pos
                audit["monocular_depth"][i] = info
    anchors = recover_windows(data, context, tracking, tracking_dir, layout, all_ids, profile,
                              excluded, sync_us, max_error)
    for i, (pose, info) in anchors.items():
        raw[i] = filtered[i] = pose
        status[i] = "flow_only"
        tags = info["source_tag_ids"]
        rows[i].update(status="flow_only", pose_source=info["method"], source_tag_ids=tags, n_valid_tags=len(tags),
                       n_views=info["n_views"], source_rms=info["source_rms"], R=pose[:3,:3], t=pose[:3,3],
                       filtered_R=pose[:3,:3], filtered_t=pose[:3,3])
        audit["visual_anchors"][i] = info
    audit["turn_refits"] = apply_turn_refits(rows, data, context, tracking, tracking_dir, layout,
                                           all_ids, excluded, sync_us, max_error)
    audit["texture_tracks"] = apply_texture_tracks(rows, data, context, tracking, tracking_dir, layout, excluded,
                                                  sync_us, max_error, all_ids)
    limits = dict(tracking, max_sync_us=sync_us, max_reprojection=max_error)
    estimates, audit["image_checks"] = bracket_estimates(data, t, max_frames, excluded, limits, context, layout, all_ids)
    for i, ((pose, a, b), (smoothed, _, _)) in estimates.items():
        source = "image_checked_interpolation" if i in audit["image_checks"] else "two_sided_hermite"
        rows[i].update(status="interpolated", pose_source=source, source_tag_ids=[], n_valid_tags=0,
                       n_views=0, source_rms=np.nan, R=pose[:3,:3], t=pose[:3,3],
                       filtered_R=smoothed[:3,:3], filtered_t=smoothed[:3,3])
        audit["interpolation_brackets"][i] = [a, b]
    if not no_filter:
        audit["bracketed_monocular_depth"] = apply_bracketed_depth(
            rows, data, cameras, tracking_dir, layout, tracking["tagsize_m"], sync_us, max_error, excluded)
    retry = {i for i in retry_rejected if i >= first and rows[i]["status"] == "lost"}
    if retry:
        data["status"] = np.array([row["status"] for row in rows])
        data["n_views"] = np.array([row["n_views"] for row in rows])
        reread, checked = retry_rejected_gaps(
            rows, data, t, limits, layout, context, all_ids, retry, excluded, max_frames)
        audit["short_gap_stereo_rereads"] = {i: info for i, (_, info) in reread.items()}
        for i, ((pose, a, b), evidence) in checked.items():
            rows[i].update(status="interpolated", pose_source="image_checked_interpolation",
                           source_tag_ids=[], n_valid_tags=0, n_views=0, source_rms=np.nan,
                           R=pose[:3, :3], t=pose[:3, 3], filtered_R=pose[:3, :3], filtered_t=pose[:3, 3])
            audit["interpolation_brackets"][i] = [a, b]
            audit["image_checks"][i] = evidence
    if not no_filter:
        from ego_offline_filter import refine_depth_and_rotation, refine_multiview_positions
        audit["multiview_position_refinements"] = refine_multiview_positions(rows, excluded)
        audit["depth_rotation_filtered_frames"] = refine_depth_and_rotation(rows, excluded)
    # Rebuild the final anchor set after all visual and short-gap checks.
    data["status"] = np.array([row["status"] for row in rows], dtype="U16")
    for i, row in enumerate(rows):
        if row["status"] in VISUAL:
            filtered[i] = matrix(row["filtered_R"], row["filtered_t"])
    audit["texture_tracks"].update(apply_texture_tracks(
        rows, data, context, tracking, tracking_dir, layout, excluded, sync_us, max_error, all_ids,
        adaptive=True, expanded=adaptive_flow))
    if not no_filter:
        from ego_visual_inertial import refine_visual_inertial
        audit["joint_refinement"] = refine_visual_inertial(
            rows, tracking_dir, context, tracking, layout, profile, excluded, sync_us, max_error)
    return audit


def store_pose(data, rows, index, stream, pose, previous):
    data["T_cam0_global_"+stream][index] = pose
    q = Rotation.from_matrix(pose[:3,:3]).as_quat()
    if previous is not None:
        before = np.array([float(rows[previous][f"{stream}_q_{v}"]) for v in "xyzw"])
        if q @ before < 0:
            q = -q
    rows[index].update({f"{stream}_t_m_{v}": x for v, x in zip("xyz", pose[:3,3])})
    rows[index].update({f"{stream}_q_{v}": x for v, x in zip("xyzw", q)})


def refine_side(source, dest, max_frames, offset, image_context=None, all_ids=(), window_profile=None, verify_images=True):
    summary = json.loads((source/"summary.json").read_text())
    original = Path(summary.get("original_results", source)).resolve()
    tracking = json.loads((original/"summary.json").read_text())
    selection = tracking.get("candidate_selection", {})
    excluded = set()
    for report in (summary, selection):
        for key in ("ambiguous_frames", "monocular_rejected_frames", "contradicted_monocular_frames", "rejected_excursion_frames"):
            excluded.update(report.get(key, []))
    with np.load(source/"global_poses.npz") as arrays:
        data = {k: arrays[k] for k in arrays.files}
    with (source/"global_poses.csv").open() as stream:
        reader = csv.DictReader(stream)
        columns, rows = list(reader.fieldnames), list(reader)
    stamps = data["timestamp_us"]
    if (not len(stamps) or np.any(np.diff(stamps) <= 0)
            or not np.array_equal(stamps, [int(r["timestamp_us"]) for r in rows])
            or not np.array_equal(data["status"], [r["status"] for r in rows])):
        raise ValueError(f"Inconsistent trajectory table in {source}")
    t = (stamps-stamps[0])*1.e-6
    first_measured = np.flatnonzero(data["status"] == "measured")
    excluded.update(range(int(first_measured[0]) if len(first_measured) else len(t)))
    settings = summary.get("settings", {})
    if offset is None:
        offset = summary.get("exposure_offset_ms")
    centered = settings.get("offline_filter") == "centered_quadratic" or settings.get("preview_pose_stream") == "filtered"
    image_stream = "filtered" if centered else "raw"
    if not centered:
        # The old live filter lags the exposure during rapid motion. Start the new
        # offline output from the same image pose as the source video's overlay.
        data["T_cam0_global_filtered"] = data["T_cam0_global_raw"].copy()
        for row in rows:
            for column in columns:
                if column.startswith("filtered_"):
                    row[column] = row[column.replace("filtered_", "raw_", 1)]
    depth, anchors, turn_refits, texture = {}, {}, {}, {}
    layout = None
    if image_context is not None:
        from ego_bracket_images import face_points, refine_monocular_depth
        layout = json.loads((source/"tag_alignment.json").read_text())
        if not layout.get("identity_confirmed", True) or not layout.get("reference_available", True):
            image_context = None
    if image_context is not None and verify_images:
        size = tracking["tagsize_m"]
        _, points = face_points(layout, size)
        depth = refine_monocular_depth(rows, data["T_cam0_global_filtered"], t, original, image_context[1],
                                      points, tracking.get("max_sync_us", 1000), excluded)
        for i, (position, _) in depth.items():
            data["T_cam0_global_filtered"][i, :3, 3] = position
            rows[i].update({f"filtered_t_m_{v}": x for v, x in zip("xyz", position)})
    data["status"] = data["status"].astype("U16")
    if image_context is not None and window_profile is not None:
        from ego_window_recovery import recover_windows
        visual_data = dict(data, n_views=np.array([int(row["n_views"]) for row in rows]))
        anchors = recover_windows(visual_data, image_context, tracking, original, layout, all_ids, window_profile, excluded,
                                  settings.get("max_sync_us", tracking.get("max_sync_us", 1000)),
                                  settings.get("max_reprojection", 2.5))
        for i, (pose, details) in anchors.items():
            prev = np.flatnonzero(data["status"][:i] != "lost")
            tags = details["source_tag_ids"]
            data["status"][i] = "flow_only"
            data["source_mask"][i] = np.isin(data["tag_ids"], tags)
            rows[i].update(status="flow_only", pose_source=details["method"], source_tag_ids=";".join(map(str,tags)),
                           n_valid_tags=len(tags), n_views=details["n_views"], source_rms_px=details["source_rms"])
            if "layout_variant" in columns and "validated_T_reference_tag" in layout:
                rows[i]["layout_variant"] = "validated"
                if "validated_layout" in data:
                    data["validated_layout"][i] = True
            for stream in ("raw", "filtered"):
                store_pose(data, rows, i, stream, pose, prev[-1] if len(prev) else None)
        turn_refits = apply_turn_refits(rows, data, image_context, tracking, original, layout, all_ids, excluded,
                                        settings.get("max_sync_us", tracking.get("max_sync_us", 1000)),
                                        settings.get("max_reprojection", 2.5))
        texture = apply_texture_tracks(rows, data, image_context, tracking, original, layout, excluded,
                                       settings.get("max_sync_us", tracking.get("max_sync_us", 1000)),
                                       settings.get("max_reprojection", 2.5), all_ids)
        # Re-evaluate estimates from the newly available visual endpoints under this run's gap limit.
        for i in np.flatnonzero(data["status"] == "interpolated"):
            data["status"][i] = "lost"
            data["source_mask"][i] = False
            if "validated_layout" in data:
                data["validated_layout"][i] = False
            if "layout_variant" in columns:
                rows[i]["layout_variant"] = ""
            for stream in ("raw", "filtered"):
                data["T_cam0_global_" + stream][i] = np.nan
                for suffix in ("t_m_x", "t_m_y", "t_m_z", "q_x", "q_y", "q_z", "q_w"):
                    rows[i][stream + "_" + suffix] = np.nan
            rows[i].update(status="lost", pose_source="lost", n_views=0, n_valid_tags=0,
                           source_rms_px=np.nan, source_tag_ids="")
    # Use independent image anchors on both exported streams. A causal filtered stream
    # can lag the raw images; require agreement on acceptability, preserve its own anchors.
    accepted, evidence = bracket_estimates(data, t, max_frames, excluded, tracking,
                                          image_context if verify_images else None, layout, all_ids)
    data["pose_source"] = np.array([r.get("pose_source", "") for r in rows], dtype="U64")
    if "pose_source" not in columns:
        columns.append("pose_source")
    for i, (raw, filtered) in accepted.items():
        origin = "image_checked_interpolation" if i in evidence else "two_sided_hermite"
        data["status"][i], data["pose_source"][i] = "interpolated", origin
        data["source_mask"][i] = False
        row = rows[i]
        row.update(status="interpolated", pose_source=origin, source_tag_ids="",
                   n_views=0, n_valid_tags=0, source_rms_px="")
        for key, (T, a, _) in (("raw", raw), ("filtered", filtered)):
            previous = i-1 if data["status"][i-1] != "lost" else a
            store_pose(data, rows, i, key, T, previous)
    bracketed_depth = {}
    if image_context is not None and (verify_images or window_profile is not None) and not settings.get("no_filter", False):
        bracketed_depth = apply_bracketed_depth(
            rows, data, image_context[1], original, layout, tracking["tagsize_m"],
            settings.get("max_sync_us", tracking.get("max_sync_us", 1000)),
            settings.get("max_reprojection", 2.5), excluded)
    if offset is not None:
        # Express exposure centres on the same nominal camera clock as timestamp_us.
        data["exposure_timestamp_us"] = stamps + int(round(offset * 1000))
        if "exposure_timestamp_us" not in columns:
            columns.append("exposure_timestamp_us")
        for row, exposure in zip(rows, data["exposure_timestamp_us"]):
            row["exposure_timestamp_us"] = int(exposure)
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest/"global_poses.npz", **data)
    with (dest/"global_poses.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    shutil.copyfile(source/"tag_alignment.json", dest/"tag_alignment.json")
    report = dict(original_results=str(original), input_results=str(source.resolve()), frames=len(t),
                  settings={**settings, "adaptive_gap_limit":max_frames, "input_image_stream":image_stream,
                            "preview_pose_stream":"filtered"},
                  interpolation_brackets={str(i):list(pair[0][1:]) for i, pair in accepted.items()},
                  bracketed_monocular_depth=bracketed_depth, image_checks=evidence, monocular_depth={str(i):info for i, (_, info) in depth.items()},
                  status_counts={str(k): int(v) for k,v in zip(*np.unique(data["status"], return_counts=True))})
    if offset is not None:
        report.update(exposure_offset_ms=offset, nominal_valid_frames=write_nominal(dest, data, t, offset))
    if window_profile is not None:
        report["window_calibration"] = window_profile
        report["visual_anchors"] = {str(i): info for i, (_, info) in anchors.items()}
        report["texture_tracks"] = {str(i): v for i, v in texture.items()}
        report["turn_refits"] = dict(summary.get("turn_refits", {}), **{str(i): v for i, v in turn_refits.items()})
    (dest/"summary.json").write_text(json.dumps(report, indent=2)+"\n")
    return len(accepted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Completed dual-gripper results")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-gap-frames", default=9, type=int)
    parser.add_argument("--verify-images", action="store_true",
                        help="Check additional interpolants in synchronized images and refine weak monocular depth")
    parser.add_argument("--window-calibration", type=Path,
                        help="Recover lost frames using a matching relative-camera calibration and five-frame verification")
    parser.add_argument("--exposure-offset-ms", type=float,
                        help="Effective image time minus nominal time, in ms; enables nominal_poses export")
    args = parser.parse_args()
    if args.max_gap_frames < 0 or (args.exposure_offset_ms is not None and not np.isfinite(args.exposure_offset_ms)):
        parser.error("Expected a nonnegative gap limit and a finite time offset")
    if (args.output.resolve() == args.results.resolve() or args.output.exists() and
            (not args.output.is_dir() or any(args.output.iterdir()))):
        parser.error("--output must be a new or empty directory")
    context, all_ids = None, set()
    window_profile = json.loads(args.window_calibration.read_text()) if args.window_calibration else None
    if args.verify_images or window_profile is not None:
        import cv2
        from track_ego_apriltag import load_recording
        originals = []
        for side in ("left", "right"):
            source = args.results / side
            report = json.loads((source/"summary.json").read_text())
            track = Path(report.get("original_results", source))
            originals.append(json.loads((track/"summary.json").read_text()))
        left, right = originals
        if (left["recording"] != right["recording"] or left["family"] != "tag36h11" or right["family"] != "tag36h11"
                or not set(left["tag_ids"]).isdisjoint(right["tag_ids"])):
            parser.error("Image recovery requires two disjoint tag36h11 groups from the same recording")
        cv2.setNumThreads(1)
        context = load_recording(Path(left["recording"]))
        all_ids = set(left["tag_ids"]) | set(right["tag_ids"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        stage = Path(temp) / "results"
        for side in ("left", "right"):
            added = refine_side(args.results/side, stage/side, args.max_gap_frames, args.exposure_offset_ms,
                                context, all_ids, window_profile, args.verify_images)
            print(f"{side}: {added} newly interpolated frames", flush=True)
        stage.replace(args.output)


if __name__ == "__main__":
    main()

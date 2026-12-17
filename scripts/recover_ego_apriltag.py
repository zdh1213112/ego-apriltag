#!/usr/bin/env python3
"""Offline recovery of short EGO tracking gaps using the calibrated tag layout.

Re-detection is distinguished from interpolation. Original results are preserved.
"""

import argparse
from copy import deepcopy
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from track_ego_apriltag import (
    AdaptiveFilter, STREAMS, export_global_results, load_recording, local_detection,
    fit_rigid_detections, flow_corners, matrix, object_points, plot_tag_results, project_pose,
    matched_frame_indices, read_matched_frames,
)


def rigid_points(alignment, size):
    points = object_points(size)
    return {int(key): points @ np.array(value)[:3, :3].T + np.array(value)[:3, 3]
            for key, value in alignment["T_reference_tag"].items()}


def bounded_short_gaps(results, max_frames, max_span_s, excluded_frames):
    excluded = set(excluded_frames)
    indices = np.flatnonzero([row["status"] == "lost" for row in results])
    runs = np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1)
    for run in runs:
        if not len(run) or len(run) > max_frames or not excluded.isdisjoint(run):
            continue
        left, right = int(run[0]) - 1, int(run[-1]) + 1
        if left < 0 or right >= len(results):
            continue
        before, after = results[left], results[right]
        span = after["time_s"] - before["time_s"]
        if not 0 < span <= max_span_s:
            continue
        if np.linalg.norm(after["t"] - before["t"]) / span > 5:
            continue
        if Rotation.from_matrix(before["R"].T @ after["R"]).magnitude() / span > 15:
            continue
        yield run, left, right


def fill_short_pose_gaps(results, max_frames=3, max_span_s=.15, *, excluded_frames=()):
    """Bounded two-sided interpolation; never extrapolate or fill long gaps."""
    completed = [dict(row) for row in results]
    for run, left, right in bounded_short_gaps(results, max_frames, max_span_s, excluded_frames):
        before, after = results[left], results[right]
        span = after["time_s"] - before["time_s"]
        slerp = Slerp([before["time_s"], after["time_s"]], Rotation.from_matrix([before["R"], after["R"]]))
        for index in run:
            row = completed[index]
            fraction = (row["time_s"] - before["time_s"]) / span
            row.update(status="interpolated", pose_source="interpolated",
                       R=slerp(row["time_s"]).as_matrix(), t=before["t"] * (1 - fraction) + after["t"] * fraction,
                       source_tag_ids=[], n_valid_tags=0, n_views=0, source_rms=np.nan)
    return completed


def reject_isolated_excursions(results, max_frames=3):
    """Flag brief, unverified jumps between two independently image-recovered poses."""
    output = [dict(row) for row in results]
    indices = np.flatnonzero([row.get("pose_source") == "original_unverified" for row in results])
    verified = {"redetected", "flow_recovered"}
    for run in np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1):
        if not len(run) or len(run) > max_frames or run[0] == 0 or run[-1] == len(results) - 1:
            continue
        left, right = results[run[0] - 1], results[run[-1] + 1]
        if left.get("pose_source") not in verified or right.get("pose_source") not in verified:
            continue
        span = right["time_s"] - left["time_s"]
        if not 0 < span <= .15 or np.linalg.norm(left["t"] - right["t"]) > .15:
            continue
        if Rotation.from_matrix(left["R"].T @ right["R"]).magnitude() > np.deg2rad(40):
            continue
        errors = []
        for index in run:
            fraction = (results[index]["time_s"] - left["time_s"]) / span
            predicted = left["t"] * (1 - fraction) + right["t"] * fraction
            errors.append(np.linalg.norm(results[index]["t"] - predicted))
        # Preserve plausible rows next to an isolated jump in the same run.
        # Both enclosing anchors still have independent image support.
        for index, error in zip(run, errors):
            if error <= .25:
                continue
            output[index].update(status="lost", pose_source="rejected_isolated_excursion",
                                 source_tag_ids=[], n_valid_tags=0, n_views=0, source_rms=np.nan)
            output[index].pop("R", None)
            output[index].pop("t", None)
    return output


def load_results(directory):
    with (directory / "global_poses.csv").open() as stream:
        table = list(csv.DictReader(stream))
    with np.load(directory / "global_poses.npz") as arrays:
        results = []
        for index, row in enumerate(table):
            result = {"frame": index, "timestamp_us": int(row["timestamp_us"]), "time_s": float(row["time_s"]),
                      "status": row["status"], "original_status": row["status"],
                      "n_valid_tags": int(row["n_valid_tags"]), "n_views": int(row["n_views"]),
                      "source_tag_ids": [int(value) for value in row["source_tag_ids"].split(";") if value],
                      "source_rms": float(row["source_rms_px"]),
                      "pose_source": "lost" if row["status"] == "lost" else "original"}
            if row["status"] != "lost":
                T = arrays["T_cam0_global_raw"][index]
                result.update(R=T[:3, :3].copy(), t=T[:3, 3].copy())
            results.append(result)
    tag_results = {}
    for tag_id in json.loads((directory / "summary.json").read_text())["tag_ids"]:
        with np.load(directory / f"tag_{tag_id}/poses.npz") as arrays:
            tag_results[tag_id] = [{"status": str(value)} for value in arrays["status"]]
    return results, tag_results


def recovery_windows(results, max_anchor_frames=45):
    focus = {index for index, row in enumerate(results) if row["status"] == "lost"}
    # Inspect isolated single-ID position spikes as well as explicit dropouts.
    # They only select re-detection windows; this does not reject fast motion.
    for index in range(1, len(results) - 1):
        before, row, after = results[index - 1:index + 2]
        if any(value["status"] == "lost" for value in (before, row, after)):
            continue
        if len(row["source_tag_ids"]) < 2 and np.linalg.norm(row["t"] - (before["t"] + after["t"]) / 2) > .20:
            focus.add(index)
    lost = np.array(sorted(focus), dtype=int)
    anchors = np.flatnonzero([row["status"] == "measured" and len(row["source_tag_ids"]) >= 2 for row in results])
    windows = []
    for run in np.split(lost, np.flatnonzero(np.diff(lost) != 1) + 1):
        if not len(run):
            continue
        before, after = anchors[anchors < run[0]], anchors[anchors > run[-1]]
        if not len(before) or not len(after):
            continue
        left, right = int(before[-1]), int(after[0])
        if run[0] - left <= max_anchor_frames and right - run[-1] <= max_anchor_frames:
            if windows and left <= windows[-1][1]:
                windows[-1] = (windows[-1][0], max(right, windows[-1][1]))
            else:
                windows.append((left, right))
    return windows


def independent_gripper_ids(directory, summary):
    """Check configured IDs, including unaligned tags, against the other side of this run."""
    other = {"left": "right", "right": "left"}.get(directory.name)
    if other is None:
        return False
    path = directory.parent / other / "summary.json"
    if not path.is_file():
        return False
    sibling = json.loads(path.read_text())
    return (sibling["recording"] == summary["recording"] and sibling["family"] == summary["family"]
            and set(summary["tag_ids"]).isdisjoint(sibling["tag_ids"]))


def filter_completed(rows, cutoff, *, preserve_baseline=False):
    state = AdaptiveFilter(cutoff)
    gap_state = None
    motion_state = None
    for row in rows:
        if row["status"] == "lost":
            motion_state = None
            continue
        if row.get("pose_source") == "bidirectional_tag_flow":
            if motion_state is None:
                motion_state = deepcopy(gap_state if gap_state is not None else state)
            row["filtered_R"], row["filtered_t"] = motion_state.update(row["R"], row["t"], row["time_s"])
            continue
        motion_state = None
        if preserve_baseline and row["pose_source"] == "pattern_redetected":
            if gap_state is None:
                gap_state = deepcopy(state)
            current = gap_state
        else:
            gap_state = None
            current = state
        row["filtered_R"], row["filtered_t"] = current.update(row["R"], row["t"], row["time_s"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Existing multi-tag output directory")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-gap-frames", type=int, default=3, help="Maximum interpolation gap; 0 disables interpolation")
    parser.add_argument("--cutoff", type=float, default=4., help="Minimum adaptive filter cutoff, Hz")
    parser.add_argument("--no-filter", action="store_true", help="Skip pose smoothing")
    parser.add_argument("--device", choices=("cpu", "cuda"),
                        help="Detector backend; follows the original tracking results when omitted")
    parser.add_argument("--max-reprojection", type=float, default=3., help="Maximum reprojection error, pixels")
    parser.add_argument("--patch-recovery", action="store_true", help="Track tag patches from nearby decoded anchors")
    parser.add_argument("--pattern-recovery", action="store_true", help="Read tag36h11 cells in at least two raw views")
    parser.add_argument("--motion-recovery", action="store_true", help="Track bounded gaps from decoded tags at both ends")
    parser.add_argument("--exposure-recovery", action="store_true",
                        help="Verify long-exposure multi-face orientation and reference-tag position independently")
    parser.add_argument("--blur-recovery", action="store_true", help="Recover lost poses by matching blurred printed faces across views")
    parser.add_argument("--refine-trajectory", action="store_true",
                        help="Verify missing gripper poses in five-frame windows and check bounded interpolation")
    parser.add_argument("--precision-recovery", action="store_true", help="Try calibrated face tracks after motion recovery")
    parser.add_argument("--max-sync-us", type=int, default=1000, help="Maximum camera offset for recovery")
    parser.add_argument("--direct-window", action="store_true", help="Joint photometric recovery of residual gaps")
    parser.add_argument("--adaptive-flow", action="store_true",
                        help="实验选项，对仍缺失的位姿使用更宽松的四目光流复核阈值")
    args = parser.parse_args(argv)
    if args.direct_window and not args.refine_trajectory:
        parser.error("--direct-window requires --refine-trajectory")
    if args.adaptive_flow and not args.refine_trajectory:
        parser.error("--adaptive-flow requires --refine-trajectory")
    if args.refine_trajectory:
        cv2.setNumThreads(1)
    args.blur_recovery |= args.refine_trajectory
    args.exposure_recovery |= args.refine_trajectory
    args.precision_recovery |= args.exposure_recovery
    args.pattern_recovery |= args.exposure_recovery
    args.motion_recovery |= args.precision_recovery
    if args.max_gap_frames < 0:
        parser.error("max-gap-frames must be nonnegative")
    if args.max_sync_us < 0:
        parser.error("max-sync-us must be nonnegative")
    if any(not np.isfinite(value) or value <= 0 for value in (args.cutoff, args.max_reprojection)):
        parser.error("cutoff and max-reprojection must be positive finite values")
    suffix = "_precision_recovered" if args.precision_recovery else "_recovered"
    if args.exposure_recovery:
        suffix = "_exposure_recovered"
    if args.blur_recovery:
        suffix += "_blur"
    if args.direct_window:
        suffix += "_direct"
    output = args.output or args.results.with_name(args.results.name + suffix)
    if output.resolve() == args.results.resolve():
        parser.error("output must differ from the original results directory")
    output.mkdir(parents=True, exist_ok=True)
    summary = json.loads((args.results / "summary.json").read_text())
    alignment = json.loads((args.results / "tag_alignment.json").read_text())
    shared_mode = bool(alignment.get("shared_tag_ids"))
    if args.direct_window and summary["tagsize_m"] != .032:
        parser.error("--direct-window requires 32 mm tags")
    if shared_mode and args.patch_recovery:
        parser.error("Shared-tag grippers require joint association instead of independent patch recovery")
    if args.blur_recovery and (summary["family"] != "tag36h11" or not shared_mode
                               or not independent_gripper_ids(args.results, summary)):
        parser.error("Blur recovery requires tag36h11 and disjoint left/right gripper IDs")
    verified_patterns = shared_mode and args.pattern_recovery
    if args.motion_recovery and (not shared_mode or not independent_gripper_ids(args.results, summary)):
        parser.error("Motion recovery requires shared gripper tracking with disjoint left/right tag IDs")
    if verified_patterns and not independent_gripper_ids(args.results, summary):
        parser.error("Gripper pattern recovery requires disjoint left/right tag IDs in the same recording")
    recording = Path(summary["recording"])
    results, tag_results = load_results(args.results)
    selection = summary.get("candidate_selection", {}) if shared_mode else {}
    for refit in selection.get("side_specific_refits", ()):
        results[refit["frame"]]["pose_source"] = "multiview_refit"
    contradicted = selection.get("contradicted_monocular_frames", ())
    for frame in contradicted:
        results[frame]["pose_source"] = "monocular_conflict"
    # Independent image recovery could reuse the opposite gripper's shared code.
    windows = [] if shared_mode else recovery_windows(results)
    points = rigid_points(alignment, summary["tagsize_m"])
    if args.pattern_recovery:
        from ego_pattern_recovery import PatternDecoder, recover_pattern_gaps
        pattern_decoder = PatternDecoder(summary["family"], points)
    priors = {}
    for left, right in windows:
        a, b = results[left], results[right]
        slerp = Slerp([a["time_s"], b["time_s"]], Rotation.from_matrix([a["R"], b["R"]]))
        for index in range(left, right + 1):
            fraction = (results[index]["time_s"] - a["time_s"]) / (b["time_s"] - a["time_s"])
            priors[index] = matrix(slerp(results[index]["time_s"]).as_matrix(), a["t"] * (1 - fraction) + b["t"] * fraction)
    from ego_detector import create_detector
    args.device = args.device or summary.get("detector_device", "cpu")
    if not shared_mode or verified_patterns or args.motion_recovery or args.blur_recovery:
        metadata, cameras, timestamps = load_recording(recording)
    if not shared_mode:
        detector = create_detector(summary["family"], args.device)
    detections = {index: [] for index in priors}
    for camera_id, stream in (STREAMS.items() if not shared_mode else ()):
        reference_times = timestamps["cam_0"][:len(results)]
        indices = matched_frame_indices(reference_times, timestamps[camera_id], args.max_sync_us)
        capture = cv2.VideoCapture(str(recording / metadata["files"][f"video_{stream}"]))
        try:
            for left, right in windows:
                gray_frames = {}
                for index, image in enumerate(read_matched_frames(capture, indices[left:right + 1], camera_id), left):
                    if image is None:
                        continue
                    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                    gray_frames[index] = gray
                    raw = [row for row in detector.detect(gray) if row["id"] in points and row["margin"] >= 25]
                    for row in raw:
                        detections[index].append({"camera": camera_id, "tag_id": row["id"],
                                                  "corners": row["lb-rb-rt-lt"], "source": "decoded"})
                    prior = priors[index]
                    for tag_id, xyz in points.items():
                        projected = project_pose(cameras[camera_id], prior[:3, :3], prior[:3, 3], xyz)
                        if np.any(projected < 4) or np.any(projected[:, 0] >= cameras[camera_id].width - 4) or np.any(projected[:, 1] >= cameras[camera_id].height - 4):
                            continue
                        found = local_detection(gray, cameras[camera_id], projected, detector, tag_id)
                        if found is not None:
                            detections[index].append({**found, "camera": camera_id, "tag_id": tag_id,
                                                      "corners": np.array(found["corners"])})
                # Track from both clear endpoints; every image pair still passes
                # forward/backward KLT checks, independently of the 3D prediction.
                for anchor, direction, source in ((right, -1, "backward_flow"), (left, 1, "forward_flow")):
                    for tag_id, xyz in points.items():
                        projected = project_pose(cameras[camera_id], priors[anchor][:3, :3], priors[anchor][:3, 3], xyz)
                        choices = [row for row in detections[anchor]
                                   if row["camera"] == camera_id and row["tag_id"] == tag_id]
                        if not choices:
                            continue
                        seed = min(choices, key=lambda row: np.mean((row["corners"] - projected) ** 2))
                        if np.sqrt(np.mean((seed["corners"] - projected) ** 2)) > 5:
                            continue
                        corners = np.array(seed["corners"])
                        stop = max(left - 1, anchor - 31) if direction < 0 else min(right + 1, anchor + 31)
                        for index in range(anchor + direction, stop, direction):
                            if index not in gray_frames or indices[index] != indices[index - direction] + direction:
                                break
                            tracked = flow_corners(gray_frames[index - direction], gray_frames[index], corners)
                            if tracked is None:
                                break
                            corners = tracked
                            detections[index].append({"camera": camera_id, "tag_id": tag_id,
                                                      "corners": tracked, "source": source})
        finally:
            capture.release()
        print(f"Re-detected {camera_id}: {len(priors)} frames", flush=True)
    diagnostics = []
    recovered = [dict(row) for row in results]
    for index in sorted(priors):
        fit = fit_rigid_detections(detections[index], cameras, points, summary["tagsize_m"], alignment,
                                   priors[index], max_error=args.max_reprojection)
        row = recovered[index]
        diagnostics.append({"frame": index, "original_status": row["status"], "detections": len(detections[index]),
                            "recovered_ids": [] if fit is None else fit["source_tag_ids"]})
        if fit is not None:
            row.update({key: value for key, value in fit.items() if key != "observations"})
            row.update(pose_source="redetected" if row["status"] == "measured" else "flow_recovered")
        elif row["status"] != "lost":
            # A linear anchor prediction cannot invalidate measurements during
            # fast head motion. Preserve them when image recovery is inconclusive.
            row["pose_source"] = "original_unverified"
        print(f'frame {index}: {results[index]["status"]} -> {row["status"]}, IDs {row["source_tag_ids"]}', flush=True)
    recovered = reject_isolated_excursions(recovered)
    rejected_indices = [i for i, row in enumerate(recovered) if row["pose_source"] == "rejected_isolated_excursion"]
    pattern_reads = []
    if args.pattern_recovery and not verified_patterns:
        pattern_reads = recover_pattern_gaps(recovered, recording, metadata, cameras, timestamps, points,
                                             summary["tagsize_m"], alignment, pattern_decoder,
                                             args.max_reprojection, args.max_sync_us)
        print(f"Re-decoded raw tag patterns in multiple views for {len(pattern_reads)} frames", flush=True)
    patch_frames = []
    if args.patch_recovery:
        from ego_patch_flow import recover_patch_gaps
        patch_frames = recover_patch_gaps(recovered, recording, metadata, cameras, timestamps, points,
                                          summary["tagsize_m"], alignment, detector,
                                          args.max_reprojection, args.max_sync_us)
        print(f"Recovered {len(patch_frames)} frames from nearby decoded tag patches", flush=True)
    ambiguous_frames = selection.get("ambiguous_frames", ())
    excluded = set(ambiguous_frames).union(contradicted)
    if args.refine_trajectory:
        excluded.update(selection.get("monocular_rejected_frames", ()))
        excluded.update(rejected_indices)
    # In the 32 mm default route every image-based pass gets the missing exposures first.
    completed = recovered if args.refine_trajectory else fill_short_pose_gaps(
        recovered, args.max_gap_frames, excluded_frames=excluded)
    # The released default filter separated gaps up to three frames. Changing the final
    # interpolation limit must not change the support or position of an image measurement.
    separate_filter = {i for run, _, _ in bounded_short_gaps(recovered, 3, .15, excluded)
                       for i in run} if args.refine_trajectory else set()
    raw_hits = {} if args.motion_recovery else None
    excluded.update(selection.get("monocular_rejected_frames", ()))
    if verified_patterns and alignment["identity_confirmed"] and alignment["reference_available"]:
        pattern_reads = recover_pattern_gaps(completed, recording, metadata, cameras, timestamps, points,
                                             summary["tagsize_m"], alignment, pattern_decoder,
                                             args.max_reprojection, args.max_sync_us, verify_views=True,
                                             excluded_frames=excluded, raw_hits=raw_hits)
    motion_frames = []
    if args.motion_recovery and alignment["identity_confirmed"] and alignment["reference_available"]:
        from ego_motion_recovery import recover_motion_gaps
        motion_frames = recover_motion_gaps(completed, recording, metadata, cameras, timestamps, points,
                                            summary["tagsize_m"], alignment, args.results.parent / "detections",
                                            args.max_reprojection, args.max_sync_us, excluded, raw_hits,
                                            precision_recovery=args.precision_recovery, exposure_recovery=args.exposure_recovery)
    cutoff = None if args.no_filter else args.cutoff
    if args.precision_recovery:
        from ego_offline_filter import smooth_offline
        # Keep the previously released filter support fixed. New poses use their individually certified estimate.
        filter_rows = [dict(status="lost", time_s=r["time_s"])
                       if i in separate_filter or r["pose_source"] == "exposure_tag_flow" else r
                       for i, r in enumerate(completed)] if args.exposure_recovery else completed
        smooth_offline(filter_rows, cutoff)
        for i, row in enumerate(completed):
            if row["status"] != "lost" and (i in separate_filter or row["pose_source"] == "exposure_tag_flow"):
                row["filtered_t"], row["filtered_R"] = row["t"].copy(), row["R"].copy()
    else:
        filter_completed(completed, cutoff, preserve_baseline=verified_patterns)
    blur_frames = []
    if args.blur_recovery:
        other = args.results.parent / ("right" if args.results.name == "left" else "left")
        other_ids = json.loads((other / "summary.json").read_text())["tag_ids"]
        all_ids = set(summary["tag_ids"]) | set(other_ids)
    if args.blur_recovery and alignment["identity_confirmed"] and alignment["reference_available"]:
        from ego_blurred_faces import recover_blurred_faces
        blur_frames = recover_blurred_faces(
            completed, recording, metadata, cameras, timestamps, args.results.parent / "detections",
            points, summary["tagsize_m"], alignment, summary["family"], all_ids,
            args.max_sync_us, args.max_reprojection, excluded)
    if args.refine_trajectory:
        from refine_ego_trajectory import refine_recovered_rows
        retry = set(contradicted).union(selection.get("monocular_rejected_frames", ()))
        retry.difference_update(ambiguous_frames, rejected_indices)
        refinement = refine_recovered_rows(completed, args.results, summary, alignment, (metadata, cameras, timestamps),
                                           all_ids, excluded, max_frames=args.max_gap_frames, sync_us=args.max_sync_us,
                                           max_error=args.max_reprojection, no_filter=args.no_filter,
                                           retry_rejected=retry, adaptive_flow=args.adaptive_flow)
        if args.direct_window:
            from ego_direct_window import recover_direct_windows

            refinement["direct_windows"] = recover_direct_windows(
                completed, summary, alignment, (metadata, cameras, timestamps), all_ids, excluded,
                args.max_sync_us, args.max_reprojection)
    export_global_results(output, completed, alignment, list(tag_results))
    plot_tag_results(output, tag_results, completed, alignment["reference_tag_id"])
    with (output / "global_poses.csv").open() as stream:
        reader = csv.DictReader(stream)
        fields, table = reader.fieldnames, list(reader)
    with (output / "global_poses.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields + ["pose_source", "original_status"])
        writer.writeheader()
        for row, result in zip(table, completed):
            writer.writerow({**row, "pose_source": result["pose_source"], "original_status": result["original_status"]})
    with np.load(output / "global_poses.npz") as arrays:
        payload = {key: arrays[key].copy() for key in arrays.files}
    payload.update(pose_source=np.array([row["pose_source"] for row in completed]),
                   original_status=np.array([row["original_status"] for row in completed]))
    np.savez_compressed(output / "global_poses.npz", **payload)
    original_lost = np.flatnonzero([row["status"] == "lost" for row in results])
    original_gaps = [run for run in np.split(original_lost, np.flatnonzero(np.diff(original_lost) != 1) + 1) if len(run)]
    for item in diagnostics:
        row = completed[item["frame"]]
        item.update(final_status=row["status"], pose_source=row["pose_source"])
    report = {"original_results": str(args.results.resolve()), "frames": len(results), "windows": windows,
              "detector_device": args.device,
              "settings": {"max_gap_frames": args.max_gap_frames, "cutoff": args.cutoff,
                           "no_filter": args.no_filter, "max_reprojection": args.max_reprojection,
                           "max_sync_us": args.max_sync_us},
              "original_gaps": [{"first_frame": int(run[0]), "last_frame": int(run[-1]), "frames": len(run),
                                  "start_time_s": results[run[0]]["time_s"], "end_time_s": results[run[-1]]["time_s"]}
                                 for run in original_gaps],
              "original_lost_frames": sum(row["status"] == "lost" for row in results),
              "remaining_lost_frames": sum(row["status"] == "lost" for row in completed),
              "redetected_original_lost_frames": sum(a["status"] == "lost" and b["pose_source"] in ("redetected", "pattern_redetected") for a, b in zip(results, completed)),
              "flow_recovered_original_lost_frames": sum(a["status"] == "lost" and b["status"] == "flow_only" for a, b in zip(results, completed)),
              "interpolated_frames": sum(row["status"] == "interpolated" for row in completed),
              "rejected_excursion_frames": rejected_indices,
              "image_supported_frames": sum(row["status"] in ("measured", "flow_only") for row in completed),
              "completed_frames": sum(row["status"] != "lost" for row in completed),
              "diagnostics": diagnostics,
              "limitations": ["Uses fixed inter-tag transforms estimated from the recording.",
                              "Interpolation is an estimate, not a visual measurement; long and unbounded gaps remain lost.",
                              "Only windows near original tracking gaps and isolated single-ID spikes are re-detected."]}
    if args.refine_trajectory:
        report.update(refinement)
        report["settings"]["refine_trajectory"] = True
        report["settings"]["adaptive_flow"] = args.adaptive_flow
        report["settings"]["direct_window"] = args.direct_window
    if args.blur_recovery:
        from ego_motion_recovery import after_first_measurement
        report["settings"]["blur_recovery"] = True
        report["blurred_face_recoveries"] = blur_frames
        report["after_first_measurement"] = after_first_measurement(completed)
    if args.patch_recovery:
        report["settings"]["patch_recovery"] = True
        report["patch_flow_frames"] = patch_frames
        report["limitations"][-1] = "Patch tracking starts from nearby decoded tags and provides flow-only poses."
    if args.pattern_recovery:
        report["settings"]["pattern_recovery"] = True
        report["pattern_redetections"] = pattern_reads
    if args.motion_recovery:
        from ego_motion_recovery import after_first_measurement
        report["settings"]["motion_recovery"] = True
        if args.precision_recovery:
            report["settings"]["precision_recovery"] = True
            if cutoff is not None:
                report["settings"]["offline_filter"] = "centered_quadratic"
        if args.exposure_recovery:
            report["settings"]["exposure_recovery"] = True
        report["motion_recoveries"] = motion_frames
        report["after_first_measurement"] = after_first_measurement(completed)
    if shared_mode:
        report.update(identity_tag_id=alignment["identity_tag_id"],
                      identity_observed_frames=selection["identity_observed_frames"],
                      ambiguous_frames=ambiguous_frames,
                      monocular_refit_frames=selection.get("monocular_refit_frames", []),
                      monocular_rejected_frames=selection.get("monocular_rejected_frames", []))
        if "side_specific_refits" in selection:
            report.update(side_specific_refits=selection["side_specific_refits"],
                          contradicted_monocular_frames=contradicted)
        report["limitations"][-1] = "Shared codes are associated jointly before recovery; ambiguous frames stay lost."
        if verified_patterns:
            report["settings"]["verify_held_out_views"] = True
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("diagnostics", "pattern_redetections")}, indent=2), flush=True)


if __name__ == "__main__":
    main()

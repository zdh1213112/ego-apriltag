"""Compare tracking runs by recording, and evaluate the offline pose filter against timestamped NOKOV poses."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ego_offline_filter import smooth_offline
from track_ego_apriltag import AdaptiveFilter


VISUAL = ("measured", "flow_only")


def read_json(path):
    return json.loads(path.read_text())


def distribution(values):
    if len(values) == 0:
        return None
    median, p95, maximum = np.percentile(values, [50, 95, 100], axis=0)
    return {"median": median.tolist(), "p95": p95.tolist(), "maximum": maximum.tolist()}


def tracking(folder):
    summary = read_json(folder / "summary.json")
    original = Path(summary["original_results"]) if "original_results" in summary else folder
    source = read_json(original / "summary.json")
    with np.load(folder / "global_poses.npz") as data:
        out = {k: data[k] for k in ("timestamp_us", "status", "T_cam0_global_raw", "T_cam0_global_filtered")}
        reference = int(data["reference_tag_id"].item())
    stamp = out["timestamp_us"]
    status = out["status"]
    if (not len(stamp) or len(status) != len(stamp) or np.any(np.diff(stamp) <= 0)
            or not np.all(np.isin(status, (*VISUAL, "interpolated", "lost")))):
        raise ValueError(f"Invalid pose timeline in {folder}")
    for key in ("T_cam0_global_raw", "T_cam0_global_filtered"):
        pose = out[key]
        if (pose.shape != (len(stamp), 4, 4) or not np.isfinite(pose[status != "lost"]).all()
                or not np.isnan(pose[status == "lost"]).all()):
            raise ValueError(f"Invalid pose matrices in {folder}/{key}")
    out["identity"] = (source["recording"], source["family"], float(source["tagsize_m"]), reference,
                       tuple(sorted(source["tag_ids"])))
    return out


def coverage(status, first):
    measured = np.flatnonzero(status == "measured")
    view = status[first:]
    missing = np.flatnonzero(view == "lost")
    runs = np.split(missing, np.flatnonzero(np.diff(missing) != 1) + 1)
    return {"first_measured": int(measured[0]) if len(measured) else None, "evaluation_frames": len(view),
            "visual_frames": int(np.isin(view, VISUAL).sum()), "interpolated": int((view == "interpolated").sum()),
            "lost": len(missing), "longest_gap_frames": max((len(g) for g in runs), default=0)}


def errors(t, R, true_t, true_R):
    return np.column_stack((1000*np.linalg.norm(t-true_t, axis=1),
                            np.rad2deg((Rotation.from_matrix(true_R).inv()*Rotation.from_matrix(R)).magnitude())))


def compare_tracking(before, after):
    if before["identity"] != after["identity"] or not np.array_equal(before["timestamp_us"], after["timestamp_us"]):
        raise ValueError("Paired runs must use the same recording, clock, family, size, tag IDs and reference")
    a, b = before["status"], after["status"]
    observed = np.flatnonzero((a == "measured") | (b == "measured"))
    start = int(observed[0]) if len(observed) else len(a)
    valid = (a != "lost") & (b != "lost")
    out = {"recording": before["identity"][0], "size_mm": 1000*before["identity"][2], "frames": len(a),
           "common_start": start if len(observed) else None, "before": coverage(a, start), "after": coverage(b, start),
           "lost_to_visual": np.flatnonzero((a == "lost") & np.isin(b, VISUAL)).tolist(),
           "visual_to_nonvisual": np.flatnonzero(np.isin(a, VISUAL) & ~np.isin(b, VISUAL)).tolist(),
           "common_valid": int(valid.sum())}
    for key, label in (("T_cam0_global_raw", "raw"), ("T_cam0_global_filtered", "filtered")):
        A, B = before[key][valid], after[key][valid]
        same = np.all(A == B, axis=(1, 2))
        out[label] = {"common_exact": int(same.sum()), "changed": int((~same).sum()),
                      "pose_difference_mm_deg": distribution(errors(B[:,:3,3], B[:,:3,:3], A[:,:3,3], A[:,:3,:3]))
                      if len(A) else None}
    return out


def inspect_gaps(folder, run, recording, metadata, cameras, timestamps, max_sync_us):
    """Count distinct zero-Hamming reads around each remaining gap in the original fisheye images."""
    import cv2
    from ego_pattern_recovery import PatternDecoder, collect_patterns, pose_guides
    from recover_ego_apriltag import rigid_points
    from track_ego_apriltag import STREAMS

    status, stamps = run["status"], run["timestamp_us"]
    first = np.flatnonzero(status == "measured")
    if not len(first):
        return []
    lost = np.flatnonzero((status == "lost") & (np.arange(len(stamps)) >= first[0]))
    if not len(lost):
        return []
    if not np.array_equal(timestamps["cam_0"][:len(stamps)], stamps):
        raise ValueError(f"Video timestamps differ from {folder}")
    rows = [dict(timestamp_us=int(t), time_s=(t-stamps[0])*1e-6, status=s, R=T[:3,:3], t=T[:3,3])
            for t, s, T in zip(stamps, status, run["T_cam0_global_raw"])]
    hits = {int(i): [] for i in lost}
    guides = {i: v for i, v in pose_guides(rows).items() if i in hits}
    _, family, size, _, _ = run["identity"]
    points = rigid_points(read_json(folder/"tag_alignment.json"), size)
    decoder = PatternDecoder(family, points)
    for c, stream in STREAMS.items():
        cap = cv2.VideoCapture(str(recording / metadata["files"]["video_" + stream]))
        try:
            collect_patterns(cap, cameras[c], timestamps[c], rows, guides, decoder, points, max_sync_us, hits)
        finally:
            cap.release()
    result = []
    for gap in np.split(lost, np.flatnonzero(np.diff(lost) != 1) + 1):
        a, b = int(gap[0]), int(gap[-1])
        evidence = {}
        for i in gap:
            reads = {(o["camera"], o["tag_id"]) for o in hits[i] if o["hamming"] == 0}
            evidence[str(i)] = sorted(reads)
        span = float((stamps[b+1] - stamps[a-1])*1e-6) if a > 0 and b+1 < len(stamps) else None
        result.append(dict(first=a, last=b, frames=len(gap), boundary_span_s=span,
                           without_exact_decode=sum(not reads for reads in evidence.values()),
                           outside_search_guide=sum(i not in guides for i in gap), reads=evidence))
    return result


def load_truth(path, take, timestamps):
    with path.open() as stream:
        table = csv.DictReader(stream)
        old_layout = "take" in table.fieldnames
        if old_layout and take is None:
            raise ValueError(f"Choose a take from the multi-recording truth file {path}")
        rows = [r for r in table if not old_layout or r["take"] == take]
    if not np.array_equal(timestamps, [int(r["ego_timestamp_us"]) for r in rows]):
        raise ValueError(f"NOKOV and tracker timestamps differ for {path}, take {take}")
    valid = np.array([r["nokov_valid" if old_layout else "nokov_available"] == "1" for r in rows])
    xyz_keys = [f"nokov_cam0_tag0_{i}_m" if old_layout else f"nokov_cam0_tag0_m_{i}" for i in "xyz"]
    quat_keys = [f"nokov_cam0_tag0_q{i}" if old_layout else f"nokov_cam0_tag0_q_{i}" for i in "xyzw"]
    t = np.full((len(rows), 3), np.nan)
    R = np.full((len(rows), 3, 3), np.nan)
    truth_rows = [rows[i] for i in np.flatnonzero(valid)]
    if truth_rows:
        t[valid] = [[float(r[k]) for k in xyz_keys] for r in truth_rows]
        R[valid] = Rotation.from_quat([[float(r[k]) for k in quat_keys] for r in truth_rows]).as_matrix()
        if not np.isfinite(t[valid]).all() or not np.isfinite(R[valid]).all():
            raise ValueError(f"Non-finite NOKOV reference pose in {path}")
    return valid, t, R


def bidirectional_flow_rotation(status, times, raw, centered, cutoff):
    """Trial filter for optical flow with measured poses immediately bracketing the run."""
    result = centered.copy()
    changed = np.zeros(len(times), dtype=bool)
    if len(times) < 3:
        return result, changed
    max_step = min(1.5 * np.median(np.diff(times)), .2)
    flow = np.flatnonzero(status == "flow_only")
    for run in np.split(flow, np.flatnonzero(np.diff(flow) != 1) + 1):
        if not len(run):
            continue
        left, right = run[0] - 1, run[-1] + 1
        if (left < 0 or right >= len(times) or status[left] != "measured" or status[right] != "measured"
                or np.max(np.diff(times[left:right+1])) > max_step):
            continue
        directions = []
        for sign, anchor, indices in ((1, left, run), (-1, right, run[::-1])):
            state = AdaptiveFilter(cutoff)
            state.update(centered[anchor], np.zeros(3), sign * times[anchor])
            rotations = [state.update(raw[i], np.zeros(3), sign * times[i])[0] for i in indices]
            directions.append(Rotation.from_matrix(np.stack(rotations)[::sign]))
        forward, backward = directions
        halfway = .5 * (forward.inv() * backward).as_rotvec()
        result[run] = (forward * Rotation.from_rotvec(halfway)).as_matrix()
        changed[run] = True
    return result, changed


def compare_filter(folder, path, take, cutoff):
    run = tracking(folder)
    if run["identity"][3] != 0:
        raise ValueError("The NOKOV evaluator expects cam0-to-tag0 poses")
    stamps, status = run["timestamp_us"], run["status"]
    valid, true_t, true_R = load_truth(path, take, stamps)
    raw, old = run["T_cam0_global_raw"], run["T_cam0_global_filtered"]
    rows = [dict(time_s=(stamp-stamps[0])*1e-6, status=str(s), t=T[:3,3], R=T[:3,:3])
            for stamp, s, T in zip(stamps, status, raw)]
    smooth_offline(rows, cutoff)
    new = raw.copy()
    for i in np.flatnonzero(status != "lost"):
        new[i, :3, 3] = rows[i]["filtered_t"]
        new[i, :3, :3] = rows[i]["filtered_R"]
    out = {"recording": run["identity"][0], "size_mm": 1000*run["identity"][2], "frames": len(stamps),
           "truth_frames": int(valid.sum()), "cutoff_hz": cutoff}
    experiment = new.copy()
    experiment[:, :3, :3], bounded = bidirectional_flow_rotation(status, (stamps - stamps[0]) * 1e-6, raw[:, :3, :3],
                                                                 new[:, :3, :3], cutoff)
    for label, subset in (("visual", np.isin(status, VISUAL)), ("measured", status == "measured"),
                          ("flow_only", status == "flow_only"), ("bounded_flow", bounded)):
        keep = valid & subset
        group = {"paired": int(keep.sum())}
        for name, T in (("previous_filtered", old), ("raw", raw), ("centered", new), ("bidirectional_trial", experiment)):
            data = errors(T[keep,:3,3], T[keep,:3,:3], true_t[keep], true_R[keep]) if keep.any() else []
            group[name] = distribution(data)
        out[label] = group
    return out


def evaluate(manifest_path, *, inspect_images=False):
    root = manifest_path.resolve().parent
    cases = read_json(manifest_path)["recordings"]
    report = {}
    for case in cases:
        name, role, analysis = case["name"], case["role"], case["analysis"]
        if name in report:
            raise ValueError(f"Duplicate case {name}")
        entry = {"role": role, "analysis": analysis}
        if analysis == "tracking_pair":
            entry["sides"] = {}
            loaded = {}
            for side in case["sides"]:
                folder = root / case["after"] / side
                after = tracking(folder)
                paired = compare_tracking(tracking(root / case["before"] / side), after)
                if inspect_images:
                    from track_ego_apriltag import load_recording
                    recording = Path(paired["recording"])
                    if recording not in loaded:
                        loaded[recording] = load_recording(recording)
                    sync = read_json(folder/"summary.json")["settings"]["max_sync_us"]
                    paired["gap_evidence"] = inspect_gaps(folder, after, recording, *loaded[recording], sync)
                entry["sides"][side] = paired
        elif analysis == "nokov_filter":
            entry["result"] = compare_filter(root/case["tracking"], root/case["truth"], case.get("take"),
                                             case["cutoff_hz"])
        else:
            raise ValueError(f"Unknown analysis {analysis}")
        report[name] = entry
    return {"pose_error_units": ["mm", "degrees"], "recordings": report}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--inspect-gaps", action="store_true", help="Re-read raw tag images in remaining tracking gaps")
    args = parser.parse_args()
    if args.inspect_gaps:
        import cv2
        cv2.setNumThreads(1)
    result = evaluate(args.manifest, inspect_images=args.inspect_gaps)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(f"Evaluated {len(result['recordings'])} recordings. Saved {args.output}")

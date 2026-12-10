#!/usr/bin/env python3
"""Select a validated layout pose when current multi-camera reference-tag measurements support it."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

from ego_motion_recovery import after_first_measurement
from evaluate_ego_recordings import tracking
from track_ego_apriltag import fit_pose, load_recording, matched_frame_indices, matrix, object_points, project_pose


def pose_error(pose, reference):
    position = 1000 * np.linalg.norm(pose[:3, 3] - reference[:3, 3])
    angle = Rotation.from_matrix(reference[:3, :3].T @ pose[:3, :3]).magnitude()
    return np.array([position, np.rad2deg(angle)])


def supported_change(before, after, hits, cameras, size, max_px):
    """Require agreement in the joint fit and every leave-one-camera-out fit."""
    if len(hits) < 3 or len({r["camera"] for r in hits}) != len(hits):
        return False
    if before is not None and (max(np.max(pose_error(a, b)) for a, b in zip(before, after)) > 2.
                               or all(np.allclose(a, b, atol=1e-9, rtol=0) for a, b in zip(before, after))):
        return False
    points = object_points(size)
    for held in [None, *hits]:
        subset = [h for h in hits if h is not held]
        fit = fit_pose(subset, cameras, size, max_error=max_px)
        if fit is None or len(fit["observations"]) != len(subset):
            return False
        ref = matrix(fit["R"], fit["t"])
        if held is None:
            full_reference = ref
        else:
            prediction = project_pose(cameras[held["camera"]], fit["R"], fit["t"], points)
            if np.sqrt(np.mean((prediction - held["corners"]) ** 2)) > max_px or max(pose_error(ref, full_reference)) > 2.:
                return False
        for j, pose in enumerate(after):
            new_error = pose_error(pose, ref)
            if before is None:
                if max(new_error) > 2.:
                    return False
            elif np.any(new_error > pose_error(before[j], ref)):
                return False
    return True


def reference_reads(original, recording, family, reference, stamps, times, sync):
    hits = [[] for _ in stamps]
    for camera in times:
        path = original.parent / "detections" / f"tag_{reference}" / f"observations_{camera}.json"
        data = json.loads(path.read_text())
        config = data["config"]
        if (Path(config["recording"]).resolve() != recording or config["family"] != family or config["id"] != reference):
            raise ValueError(f"Mismatched reference-tag detections in {path}")
        for i, j in enumerate(matched_frame_indices(stamps, times[camera], sync)):
            if j < 0:
                continue
            choices = data["candidates"][j]
            if len(choices) == 1:
                row = choices[0]
                if row["source"] == "decoded" and row["hamming"] == 0 and (row["margin"] or 0) >= 35:
                    if row["timestamp_us"] != times[camera][j] or row["camera"] != camera or row["tag_id"] != reference:
                        raise ValueError(f"Mismatched reference observation in {path}")
                    hits[i].append(dict(row, corners=np.asarray(row["corners"])))
    return hits


def select_side(baseline, replay, output):
    base, alternative = tracking(baseline), tracking(replay)
    reports = [json.loads((d/"summary.json").read_text()) for d in (baseline, replay)]
    layouts = [json.loads((d/"tag_alignment.json").read_text()) for d in (baseline, replay)]
    if (base["identity"] != alternative["identity"] or not np.array_equal(base["timestamp_us"], alternative["timestamp_us"])
            or reports[0]["settings"] != reports[1]["settings"] or layouts[0]["identity_tag_id"] != layouts[1]["identity_tag_id"]
            or not all(d.get("identity_confirmed") and d.get("reference_available") for d in layouts)):
        raise ValueError("The two runs must match in recording, tag configuration, identity, settings and clock")
    recording, family, size, reference, _ = base["identity"]
    stamps = base["timestamp_us"]
    settings = reports[0]["settings"]
    original = Path(reports[0]["original_results"])
    changed_layout = any(c.get("layout_validation") for c in layouts[1]["candidate_calibrations"])
    chosen = np.zeros(len(stamps), dtype=bool)
    if changed_layout:
        _, cameras, times = load_recording(Path(recording))
        if not np.array_equal(times["cam_0"][:len(stamps)], stamps):
            raise ValueError("Image and trajectory timestamps differ")
        hits = reference_reads(original, Path(recording).resolve(), family, reference, stamps, times, settings["max_sync_us"])
        verified_flow = {int(row["frame"]) for row in reports[1].get("motion_recoveries", [])}
        blocked = set().union(*(report.get(key, []) for report in reports for key in
                                ("ambiguous_frames", "monocular_rejected_frames", "contradicted_monocular_frames")))
        for i, (a, b) in enumerate(zip(base["status"], alternative["status"])):
            measured = a == b == "measured"
            recovered = a == "lost" and b == "flow_only" and i in verified_flow
            if i in blocked or len(hits[i]) < 3 or not (measured or recovered):
                continue
            poses = ("T_cam0_global_raw", "T_cam0_global_filtered")
            before = [base[key][i] for key in poses] if measured else None
            after = [alternative[key][i] for key in poses]
            chosen[i] = supported_change(before, after, hits[i], cameras, size, min(1.5, settings["max_reprojection"]))

    with (baseline/"global_poses.csv").open() as f, (replay/"global_poses.csv").open() as g:
        left, right = csv.DictReader(f), csv.DictReader(g)
        if left.fieldnames != right.fieldnames or "layout_variant" in left.fieldnames:
            raise ValueError("Incompatible replay CSV schema")
        fields, base_rows, candidate_rows = left.fieldnames, list(left), list(right)
    with np.load(baseline/"global_poses.npz") as a, np.load(replay/"global_poses.npz") as b:
        if not np.array_equal(a["tag_ids"], b["tag_ids"]):
            raise ValueError("Expected the same order for tag source masks")
        arrays = {k: a[k] for k in a.files}
        for k in ("T_cam0_global_raw", "T_cam0_global_filtered", "status", "source_mask", "pose_source"):
            if a[k].shape != b[k].shape:
                raise ValueError(f"Incompatible arrays for {k}")
            arrays[k] = np.where(chosen.reshape((-1,) + (1,) * (a[k].ndim - 1)), b[k], a[k])
    if not all(np.array_equal(stamps, [int(r["timestamp_us"]) for r in table]) for table in (base_rows, candidate_rows)):
        raise ValueError("CSV and NPZ timestamps differ")
    rows = [dict(candidate_rows[i] if flag else old, layout_variant="validated" if flag else "original",
                 original_status=old["original_status"]) for i, (old, flag) in enumerate(zip(base_rows, chosen))]
    # Each input CSV maintains quaternion signs within its own trajectory. Align them again at switches.
    for label in ("raw_q_", "filtered_q_"):
        prev = None
        keys = [label + axis for axis in "xyzw"]
        for r in rows:
            if r["status"] == "lost":
                continue
            q = np.array([float(r[k]) for k in keys])
            if prev is not None and q @ prev < 0:
                q = -q
                r.update(zip(keys, q))
            prev = q
    output.mkdir()
    with (output/"global_poses.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[*fields, "layout_variant"])
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(output/"global_poses.npz", **arrays, validated_layout=chosen)
    layout = dict(layouts[0], validated_T_reference_tag=layouts[1]["T_reference_tag"])
    (output/"tag_alignment.json").write_text(json.dumps(layout, indent=2) + "\n")
    summary = dict(original_results=str(original.resolve()), baseline=str(baseline.resolve()), replay=str(replay.resolve()),
                   settings=settings, frames=len(rows), identity_tag_id=layout["identity_tag_id"],
                   selected_frames=np.flatnonzero(chosen).tolist(),
                   recovered_frames=np.flatnonzero(chosen & (base["status"] == "lost")).tolist(),
                   after_first_measurement=after_first_measurement(rows))
    (output/"summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(output.name, "revised", int(chosen.sum()), "recovered", len(summary["recovered_frames"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error("Select a new output directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as workspace:
        stage = Path(workspace)/"result"
        stage.mkdir()
        for side in ("left", "right"):
            select_side(args.baseline/side, args.replay/side, stage/side)
        stage.rename(output)


if __name__ == "__main__":
    main()

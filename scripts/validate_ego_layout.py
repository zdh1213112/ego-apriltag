#!/usr/bin/env python3
"""Refine gripper tag offsets using direct multiview reads and check them across recordings of one mount."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from recover_ego_apriltag import independent_gripper_ids
from track_ego_apriltag import fit_pose, load_recording, matched_frame_indices, matrix


def read_json(path):
    return json.loads(path.read_text())


def load_side(folder, stride):
    alignment = read_json(folder / "tag_alignment.json")
    summary = read_json(folder / "summary.json")
    tracking = Path(summary.get("original_results", folder))
    settings = read_json(tracking / "summary.json")
    recording = Path(settings["recording"]).resolve()
    reference = alignment["reference_tag_id"]
    if not alignment.get("identity_confirmed") or not alignment.get("reference_available"):
        raise ValueError(f"Missing gripper identity or reference in {folder}")
    if not independent_gripper_ids(tracking, settings):
        raise ValueError(f"Calibration needs disjoint tag IDs on the two grippers in {folder}")
    tags = [int(k) for k in alignment["T_reference_tag"]]
    config = (settings["family"], settings["tagsize_m"], reference, alignment["identity_tag_id"],
              tuple(sorted(settings["tag_ids"])))
    with np.load(folder / "global_poses.npz") as archive:
        stamps = archive["timestamp_us"]
    _, cameras, times = load_recording(recording)
    if not len(stamps) or np.any(np.diff(stamps) <= 0) or not np.array_equal(stamps, times["cam_0"][:len(stamps)]):
        raise ValueError(f"Tracker and camera timestamps differ in {folder}")
    sync = summary.get("settings", {}).get("max_sync_us", settings.get("max_sync_us", 1000))
    indices = np.arange(0, len(stamps), stride)
    mapping = {c: matched_frame_indices(stamps[indices], times[c], sync) for c in cameras}
    cache = tracking.parent / "detections"
    poses = {}
    for tag in tags:
        views = [[] for _ in indices]
        for camera, frame_indices in mapping.items():
            path = cache / f"tag_{tag}" / f"observations_{camera}.json"
            observations = read_json(path)
            cfg = observations["config"]
            if (Path(cfg["recording"]).resolve() != recording or cfg["id"] != tag or cfg["family"] != config[0]):
                raise ValueError(f"Detection cache does not match {folder}: {path}")
            candidates = observations["candidates"]
            for target, idx in enumerate(frame_indices):
                if idx < 0 or idx >= len(candidates):
                    continue
                hits = candidates[idx]
                if len(hits) != 1:
                    continue
                hit = hits[0]
                if (hit["camera"] == camera and hit["tag_id"] == tag and hit["hamming"] == 0
                        and hit["source"] == "decoded" and (hit["margin"] or 0) >= 35):
                    if hit["timestamp_us"] != times[camera][idx]:
                        raise ValueError(f"Detection timestamp mismatch in {path} at {idx}")
                    views[target].append(dict(hit, corners=np.asarray(hit["corners"])))
        poses[tag] = {}
        for frame, rows in zip(indices, views):
            if len(rows) >= 3:
                fit = fit_pose(rows, cameras, settings["tagsize_m"], max_error=1.5)
                if fit is not None and len(fit["observations"]) >= 3:
                    poses[tag][int(frame)] = matrix(fit["R"], fit["t"])
    # Neither tag uses the existing layout or a time prior during the independent pose fits.
    pairs = {}
    for tag in tags:
        if tag == reference:
            continue
        frames = sorted(poses[tag].keys() & poses[reference].keys())
        samples = [np.linalg.solve(poses[tag][i], poses[reference][i]) for i in frames]
        pairs[tag] = np.array(frames, dtype=int), np.array(samples).reshape(-1, 4, 4)
    old_inliers = {int(i) for tag in alignment.get("candidate_calibrations", [])
                   for i in tag.get("inlier_frames", [])}
    return dict(folder=folder, recording=recording, config=config, pairs=pairs, frames=len(stamps),
                first_stamp=int(stamps[0]),
                alignment=alignment, previous_inliers=old_inliers)


def estimate_offset(samples):
    # Fit in the observed tag's local frame. Its origin-to-reference vector determines
    # the predicted position when the reference marker is hidden.
    rotations = Rotation.from_matrix(samples[:, :3, :3])
    center = rotations.mean()
    residual = (center.inv() * rotations).as_rotvec()
    rotation = center * Rotation.from_rotvec(np.median(residual, axis=0))
    return matrix(rotation.as_matrix(), np.median(samples[:, :3, 3], axis=0))


def compare_offsets(previous, candidate, samples):
    output = {"samples": len(samples)}
    for name, transform in (("previous", previous), ("candidate", candidate)):
        position = 1000 * np.linalg.norm(samples[:, :3, 3] - transform[:3, 3], axis=1)
        orientation = (Rotation.from_matrix(transform[:3, :3]).inv()
                       * Rotation.from_matrix(samples[:, :3, :3])).magnitude()
        values = np.column_stack((position, np.rad2deg(orientation)))
        output[name] = np.percentile(values, [50, 95], axis=0).tolist()
    output["passes"] = bool(np.all(np.asarray(output["candidate"]) <= output["previous"]))
    return output


def distributed(frames, count):
    return len(frames) >= 12 and len(np.unique(frames * 12 // count)) >= 3


def replay_offsets(offsets, reference, identity, case):
    """Keep association in the private tag frame and preserve the requested output reference."""
    previous = case["previous_T_reference_tag"]
    ref_from_private = np.linalg.inv(offsets[reference])
    if set(map(int, previous)) != set(offsets) or any(
            not np.allclose(ref_from_private @ value, previous[str(tag)], atol=1e-8, rtol=0)
            for tag, value in offsets.items()):
        raise ValueError("The report was evaluated with a different initial layout")
    changes = case["validated_T_reference_tag"]
    if not changes:
        return offsets.copy()
    target = {tag: np.asarray(previous[str(tag)]) for tag in offsets}
    for key, value in changes.items():
        tag = int(key)
        transform = np.asarray(value, dtype=float)
        if (tag == reference or tag not in target or not case["comparisons"][key]["accepted"]
                or transform.shape != (4, 4) or not np.isfinite(transform).all()
                or not np.allclose(transform[3], [0, 0, 0, 1])
                or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-6)
                or not np.isclose(np.linalg.det(transform[:3, :3]), 1.)):
            raise ValueError(f"Invalid validated transform for tag {tag}")
        target[tag] = transform
    private_from_ref = np.linalg.inv(target[identity])
    return {k: private_from_ref @ v if k != identity else np.eye(4) for k, v in target.items()}


def apply_validated_layouts(args, groups, calibrated):
    seen = set()
    for path in args.validated_layout:
        report = read_json(Path(path))
        cases = [c for c in report["recordings"] if Path(c["recording"]).resolve() == args.recording.resolve()]
        if len(cases) != 1 or report["family"] != args.family:
            raise ValueError(f"Layout report does not match the recording and family: {path}")
        case = cases[0]
        names = [s for s, ids in groups.items() if ids[0] == case["reference_tag_id"]
                 and sorted(ids) == case["tag_ids"] and calibrated[s][0] == case["identity_tag_id"]]
        if len(names) != 1 or names[0] in seen or args.tagsizes[names[0]] != report["tagsize_m"]:
            raise ValueError(f"Layout report does not match a unique gripper and size: {path}")
        side = names[0]
        identity, anchors, offsets, evidence = calibrated[side]
        updated = replay_offsets(offsets, groups[side][0], identity, case)
        for key in case["validated_T_reference_tag"]:
            entry = evidence.get(int(key) if int(key) != identity else groups[side][0])
            if entry is not None:
                entry["layout_validation"] = dict(report=str(Path(path).resolve()), reference_tag_id=groups[side][0],
                                                  refined_tag_id=int(key))
        calibrated[side] = identity, anchors, updated, evidence
        seen.add(side)


def validate(recordings, stride):
    if stride < 1 or len(recordings) < 2:
        raise ValueError("Use a positive stride and at least two independent recordings of the same physical mount")
    sides = [load_side(folder, stride) for folder in recordings]
    if (len({s["config"] for s in sides}) != 1 or len({s["recording"] for s in sides}) != len(sides)
            or len({s["first_stamp"] for s in sides}) != len(sides)):
        raise ValueError("Use distinct recordings with identical family, size, IDs, identity and reference")
    out = []
    for i, side in enumerate(sides):
        base = side["alignment"]["T_reference_tag"]
        validated = {}
        tags = {}
        for tag, (frames, samples) in side["pairs"].items():
            blocks = frames * 12 // side["frames"]
            train = blocks % 2 == 0
            test = ~train & ~np.isin(frames, list(side["previous_inliers"]))
            result = tags[str(tag)] = dict(frames=len(frames), training=frames[train].tolist(),
                                            validation=frames[test].tolist(), accepted=False)
            if not all(distributed(frames[mask], side["frames"]) for mask in (train, test)):
                result["decision"] = "insufficient_temporal_support"
                continue
            candidate = estimate_offset(samples[train])
            previous = np.linalg.inv(base[str(tag)])
            result["same_recording"] = compare_offsets(previous, candidate, samples[test])
            result["other_recordings"] = {}
            passes = result["same_recording"]["passes"]
            for j, other in enumerate(sides):
                if i == j:
                    continue
                pair = other["pairs"].get(tag)
                if pair is None or not distributed(pair[0], other["frames"]):
                    check = {"passes": False, "samples": len(pair[0]) if pair is not None else 0,
                             "decision": "insufficient_temporal_support"}
                else:
                    check = compare_offsets(previous, candidate, pair[1])
                result["other_recordings"][str(other["recording"])] = check
                passes &= check["passes"]
            result["accepted"] = passes
            result["decision"] = "accepted" if passes else "validation_failed"
            if passes:
                validated[str(tag)] = np.linalg.inv(candidate).tolist()
        out.append(dict(results=str(side["folder"].resolve()), recording=str(side["recording"]),
                        reference_tag_id=side["config"][2], identity_tag_id=side["config"][3],
                        tag_ids=list(side["config"][4]), previous_T_reference_tag=base,
                        comparisons=tags, validated_T_reference_tag=validated))
    return {"stride": stride, "error_table_rows": ["median", "p95"], "error_table_columns": ["mm", "degrees"],
            "family": sides[0]["config"][0], "tagsize_m": sides[0]["config"][1], "recordings": out}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path, help="Same gripper side in distinct tracking results")
    parser.add_argument("--stride", type=int, default=7, help="Sample every Nth camera frame")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.results, args.stride)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for case in result["recordings"]:
        print(Path(case["recording"]).name, "validated tag IDs", sorted(case["validated_T_reference_tag"]))

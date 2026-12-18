"""Associate shared AprilTag IDs with two independently anchored grippers."""

from collections import Counter
from itertools import combinations

import numpy as np
from scipy.spatial.transform import Rotation

from ego_grippers import gripper_identity
from ego_pattern_recovery import check_held_out_views
from track_ego_apriltag import (
    AdaptiveFilter, fit_pose, fit_rigid_detections, matrix, monocular_candidates, object_points,
    project_pose, rigid_fit, rigid_transform_consensus, triangulate,
)


MAX_PRIOR_GAP_S = .15
ASSIGNMENT_MARGIN_PX = 1.5


def anchored_poses(frames, cameras, size, max_error):
    """The private ID supplies identity independently of every shared observation."""
    anchors = []
    for frame in frames:
        counts = Counter(row["camera"] for row in frame if row["hamming"] == 0)
        unique = [row for row in frame if row["hamming"] == 0 and counts[row["camera"]] == 1]
        fit = fit_pose(unique, cameras, size, max_error=max_error)
        if fit is None:
            anchors.append(None)
            continue
        anchors.append({"R": fit["R"], "t": fit["t"], "observations": fit["observations"],
                        "source_rms": fit["rms"]})
    return anchors


def metric_tag_poses(observations, cameras, points, size, max_error):
    """Use triangulated edge lengths to reject pairs from different tags or sizes."""
    poses = []
    for first, second in combinations(observations, 2):
        if first["camera"] == second["camera"]:
            continue
        try:
            xyz = triangulate((first, second), cameras)
        except (ValueError, np.linalg.LinAlgError):
            continue
        edges = np.linalg.norm(xyz - np.roll(xyz, 1, axis=0), axis=1)
        if abs(np.median(edges) / size - 1) > .12 or np.max(np.abs(edges / size - 1)) > .25:
            continue
        R, t = rigid_fit(points, xyz)
        if all(reprojection_error(row, cameras, R, t, points) <= max_error for row in (first, second)):
            poses.append((R, t))
    return poses


def reprojection_error(row, cameras, R, t, points):
    projected = project_pose(cameras[row["camera"]], R, t, points)
    return float(np.sqrt(np.mean(np.square(projected - row["corners"]))))


def calibrate_from_anchors(anchors, frames, cameras, size, args, *, side_specific=False):
    points = object_points(size)
    available = [i for i, pose in enumerate(anchors) if pose is not None and frames[i]]
    if len(available) < 3:
        return None
    sample = np.array(available)[np.linspace(0, len(available) - 1, min(96, len(available)), dtype=int)]
    samples = [metric_tag_poses(frames[i], cameras, points, size, args.max_reprojection) for i in sample]
    metric = sum(bool(poses) for poses in samples) >= 3
    if not metric:
        samples = [[candidate for row in frames[i]
                    for candidate in monocular_candidates(row, cameras[row["camera"]], points)]
                   for i in sample]
    fit = anchor_consensus(anchors, sample, samples, args, "triangulated" if metric else "monocular")
    if fit is not None or not side_specific:
        return fit

    # For a side-specific ID, triangulations from different camera pairs can
    # disagree even when they observe the same physical tag. Fit all its views
    # together so each frame contributes one pose to the ambiguity check.
    samples = []
    duplicate_frames = 0
    for i in sample:
        rows = [row for row in frames[i] if row["hamming"] == 0]
        if len({row["camera"] for row in rows}) < len(rows):
            samples.append([])
            duplicate_frames += 1
            continue
        pose = None
        if len(rows) >= 2 and len(anchors[i]["observations"]) >= 2:
            pose = fit_pose(rows, cameras, size, max_error=args.max_reprojection)
        samples.append([(pose["R"], pose["t"])] if pose and len(pose["observations"]) >= 2 else [])
    fit = anchor_consensus(anchors, sample, samples, args, "multiview_fit")
    # Repeatedly seeing two instances can itself support a competing identity.
    if fit is None or duplicate_frames >= .8 * fit[0]["support_frames"]:
        return None
    return fit


def anchor_consensus(anchors, sample, samples, args, method):
    rotations, translations, indices = [], [], []
    for frame, poses in zip(sample, samples):
        anchor = anchors[frame]
        for R, t in poses:
            if not np.isfinite(t).all() or not .03 < np.linalg.norm(t) < 20:
                continue
            rotations.append(anchor["R"].T @ R)
            translations.append(anchor["R"].T @ (t - anchor["t"]))
            indices.append(frame)
    limits = dict(max_translation=args.alignment_max_translation, max_rotation_deg=args.alignment_max_rotation)
    fit = rigid_transform_consensus(rotations, translations, indices, min_fraction=.5, **limits)
    if fit is None:
        return None
    other = ~fit["inliers"]
    alternative = rigid_transform_consensus(np.asarray(rotations)[other], np.asarray(translations)[other],
                                            np.asarray(indices)[other], min_fraction=0, **limits)
    if alternative is not None and alternative["support_frames"] >= .8 * fit["support_frames"]:
        return None
    return fit, method, np.unique(np.asarray(indices)[fit["inliers"]]).tolist()


def calibrate_gripper(identity, tag_ids, candidate_frames, cameras, size, args, *, side_specific):
    anchors = anchored_poses(candidate_frames[identity], cameras, size, args.max_reprojection)
    transforms = {identity: np.eye(4)}
    evidence = {}
    for tag_id in tag_ids:
        if tag_id != identity:
            calibrated = calibrate_from_anchors(anchors, candidate_frames[tag_id], cameras, size, args,
                                                side_specific=side_specific)
            if calibrated is not None:
                fit, method, support = calibrated
                transforms[tag_id] = fit["T"]
                evidence[tag_id] = {"tag_id": tag_id, "support_frames": len(support), "inlier_frames": support,
                                    "method": method, "accepted": True}
    return identity, anchors, transforms, evidence


def reject_overlapping_calibrations(calibrated, args):
    """Reject an offset if both identity anchors repeatedly claim the same tag pose."""
    _, left_anchors, left_offsets, left_evidence = calibrated["left"]
    _, right_anchors, right_offsets, right_evidence = calibrated["right"]
    angle_limit = np.deg2rad(args.alignment_max_rotation)
    for tag in left_evidence.keys() & right_evidence.keys():
        left = left_evidence[tag]
        right = right_evidence[tag]
        sampled_frames = set(left["inlier_frames"]).union(right["inlier_frames"])
        conflicts = set()
        for frame in sampled_frames:
            a, b = left_anchors[frame], right_anchors[frame]
            if a is None or b is None:
                continue
            Ta = matrix(a["R"], a["t"]) @ left_offsets[tag]
            Tb = matrix(b["R"], b["t"]) @ right_offsets[tag]
            distance = np.linalg.norm(Ta[:3, 3] - Tb[:3, 3])
            angle = Rotation.from_matrix(Ta[:3, :3].T @ Tb[:3, :3]).magnitude()
            if distance <= args.alignment_max_translation and angle <= angle_limit:
                conflicts.add(frame)
        for evidence, offsets in ((left, left_offsets), (right, right_offsets)):
            if len(conflicts.intersection(evidence["inlier_frames"])) >= max(3, .8 * evidence["support_frames"]):
                evidence.update(accepted=False, rejection_reason="Both grippers claim the same shared tag pose")
                del offsets[tag]


def nearby_pose(poses, time_s):
    if not poses:
        return None, 0.
    last, fit = poses[-1]
    gap = abs(time_s - last)
    if gap > MAX_PRIOR_GAP_S:
        return None, gap
    t = fit["t"].copy()
    if len(poses) > 1:
        previous, prior = poses[-2]
        dt = last - previous
        if 0 < abs(dt) <= .05:
            t += (t - prior["t"]) / dt * np.clip(time_s - last, -.045, .045)
    return matrix(fit["R"], t), gap


def assign_shared(rows, priors, points, gates, cameras):
    """Give each observed polygon to at most one side using both predicted poses."""
    predictions = {}
    assigned = {side: [] for side in points}
    ambiguous = set()
    for row in rows:
        camera, tag_id = row["camera"], row["tag_id"]
        costs = []
        for side, prior in priors.items():
            if prior is None or tag_id not in points[side]:
                continue
            key = side, camera, tag_id
            if key not in predictions:
                predictions[key] = project_pose(cameras[camera], prior[:3, :3], prior[:3, 3], points[side][tag_id])
            error = float(np.sqrt(np.mean(np.square(predictions[key] - row["corners"]))))
            if error <= gates[side]:
                costs.append((error, side))
        costs.sort()
        if len(costs) == 2 and costs[1][0] - costs[0][0] < ASSIGNMENT_MARGIN_PX:
            ambiguous.update(side for _, side in costs)
        elif costs:
            assigned[costs[0][1]].append(row)
    return assigned, ambiguous


def scan_direction(indices, shared_frames, anchors, points, alignments, sizes, cameras, times, max_error):
    recent = {side: [] for side in anchors}
    tracks = {side: [None] * len(times) for side in anchors}
    conflicts = {side: set() for side in anchors}
    for i in indices:
        priors, gates = {}, {}
        for side, values in anchors.items():
            anchor = values[i]
            if anchor is not None:
                prior, gap = matrix(anchor["R"], anchor["t"]), 0.
            else:
                prior, gap = nearby_pose(recent[side], times[i])
            priors[side] = prior
            gates[side] = min(18., 2 * max_error + 180 * gap)
        assigned, ambiguous = assign_shared(shared_frames[i], priors, points, gates, cameras)
        for side, prior in priors.items():
            anchor = anchors[side][i]
            observations = [] if anchor is None else anchor["observations"]
            fit = None
            if assigned[side]:
                fit = fit_rigid_detections(
                    [*observations, *assigned[side]], cameras, points[side], sizes[side],
                    alignments[side], prior, max_error, prior_only=True, initial_gate=gates[side])
            if fit is not None and anchor is not None:
                observed = {id(row) for row in fit["observations"]}
                if not observed.intersection(map(id, observations)):
                    fit = None
            fit = anchor if fit is None else fit
            if fit is not None:
                tracks[side][i] = fit
                recent[side] = [*recent[side][-1:], (times[i], fit)]
            elif side in ambiguous:
                conflicts[side].add(i)
    return tracks, conflicts


def reconcile_frame(index, forward, backward, forward_conflicts, backward_conflicts, anchors):
    chosen, ambiguous = {}, set()
    for side, values in anchors.items():
        a, b = forward[side][index], backward[side][index]
        if a is not None and b is not None:
            disagree = (np.linalg.norm(a["t"] - b["t"]) > .02
                        or Rotation.from_matrix(a["R"].T @ b["R"]).magnitude() > np.deg2rad(15))
        else:
            disagree = index in forward_conflicts[side] or index in backward_conflicts[side]
        if disagree:
            chosen[side] = values[index]
            ambiguous.add(side)
        else:
            candidates = [fit for fit in (a, b) if fit is not None]
            chosen[side] = max(candidates, key=lambda fit: (len(fit["observations"]), -fit["source_rms"]),
                               default=None)
    used = {side: {id(row) for row in fit["observations"]} if fit is not None else set()
            for side, fit in chosen.items()}
    if used["left"].intersection(used["right"]):
        for side in chosen:
            chosen[side] = anchors[side][index]
            ambiguous.add(side)
    return chosen, ambiguous


def same_neighborhood(a, b, meters, degrees):
    return (np.linalg.norm(a[:3, 3] - b[:3, 3]) <= meters
            and Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude() <= np.deg2rad(degrees))


def contradicted_single_tag(current, rows, cameras, tag_points, size, identity_from_tag, neighbors, max_error):
    """Veto a flipped single-view solution only with both image and temporal evidence."""
    if len(current["observations"]) != 1 or not neighbors:
        return False
    original, = current["observations"]
    same_tag = [row for row in rows if row["tag_id"] == original["tag_id"] and row["hamming"] <= 1]
    if (len(same_tag) < 2 or len({row["camera"] for row in same_tag}) != len(same_tag)
            or not any(row is original for row in same_tag)):
        return False
    R, t = current["R"], current["t"]
    if not any(reprojection_error(row, cameras, R, t, tag_points) > max_error for row in same_tag):
        return False
    fit = fit_pose(same_tag, cameras, size, max_error=max_error)
    if fit is None or len(fit["observations"]) != len(same_tag):
        return False
    alternate = matrix(fit["R"], fit["t"]) @ np.linalg.inv(identity_from_tag)
    original_pose = matrix(R, t)
    angle = Rotation.from_matrix(R.T @ alternate[:3, :3]).magnitude()
    return (angle > np.deg2rad(30.)
            and all(same_neighborhood(alternate, neighbor, .030, 12.)
                    and not same_neighborhood(original_pose, neighbor, .030, 30.) for neighbor in neighbors))


def recheck_side_specific_poses(poses, frames, offsets, reference, cameras, size, times, max_error):
    """Jointly solve weak frames from decoded IDs unique to this side, before filtering."""
    report = {"side_specific_refits": [], "contradicted_monocular_frames": []}
    if reference not in offsets:
        return report
    # Evaluate translation sensitivity at the exported reference tag, whose origin
    # can be several centimetres from the private tag used internally by the tracker.
    reference_from_identity = np.linalg.inv(offsets[reference])
    transforms = {tag: reference_from_identity @ offset for tag, offset in offsets.items()}
    transforms[reference] = np.eye(4)
    points = {tag: object_points(size) @ T[:3, :3].T + T[:3, 3] for tag, T in transforms.items()}
    alignment = {"T_reference_tag": transforms}
    views = [len({o["camera"] for o in p["observations"]}) if p else 0 for p in poses]
    errors = [p["source_rms"] for n, p in zip(views, poses) if n >= 3]
    rms_limit = min(max_error, float(np.percentile(errors, 95))) if errors else None
    for i, n in enumerate(views):
        if n >= 2:
            continue
        rows = [o for tag in offsets for o in frames[tag][i] if o["source"] in ("decoded", "rectified")]
        exact = [o for o in rows if o["hamming"] == 0]
        if (rms_limit is not None and len({o["camera"] for o in exact}) >= 3
                and len({o["tag_id"] for o in exact}) >= 2
                and len({(o["camera"], o["tag_id"]) for o in exact}) == len(exact)):
            fit = fit_rigid_detections(exact, cameras, points, size, alignment, max_error=max_error)
            if fit and len(fit["observations"]) == len(exact) and fit["source_rms"] <= rms_limit:
                check = check_held_out_views(fit, cameras, points, size, alignment, max_error)
                if check is not None:
                    T = matrix(fit["R"], fit["t"]) @ reference_from_identity
                    poses[i] = dict(fit, R=T[:3, :3], t=T[:3, 3])
                    report["side_specific_refits"].append(dict(frame=i, rms_px=fit["source_rms"],
                                                               baseline_p95_limit_px=rms_limit, **check))
                    continue
        if n == 1 and len(poses[i]["observations"]) == 1:
            # Only use adjacent, independently multiview frames as motion witnesses.
            neighbors = [matrix(poses[j]["R"], poses[j]["t"]) for j in (i - 1, i + 1)
                         if 0 <= j < len(poses) and views[j] >= 2 and abs(times[j] - times[i]) <= .05]
            tag = poses[i]["observations"][0]["tag_id"]
            offset = offsets[tag]
            identity_points = object_points(size) @ offset[:3, :3].T + offset[:3, 3]
            if contradicted_single_tag(poses[i], rows, cameras, identity_points, size, offset, neighbors, max_error):
                poses[i] = None
                report["contradicted_monocular_frames"].append(i)
    return report


def recheck_monocular_spikes(resolved, shared_frames, points, alignments, sizes, cameras, times, max_error):
    """Use the enclosing multiview poses to re-test an isolated private-tag pose."""
    reports = {side: {"monocular_refit_frames": [], "monocular_rejected_frames": []} for side in resolved}
    for side, poses in resolved.items():
        other = resolved["right" if side == "left" else "left"]
        for index in range(1, len(poses) - 1):
            current = poses[index]
            if current is None or len(current["observations"]) != 1:
                continue
            before, after = poses[index - 1], poses[index + 1]
            if any(pose is None or len({row["camera"] for row in pose["observations"]}) < 2
                   for pose in (before, after)):
                continue
            span = times[index + 1] - times[index - 1]
            a, b = (matrix(pose["R"], pose["t"]) for pose in (before, after))
            if not 0 < span <= MAX_PRIOR_GAP_S or not same_neighborhood(a, b, .030, 12.):
                continue
            fraction = (times[index] - times[index - 1]) / span
            delta = Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).as_rotvec()
            prior = matrix(a[:3, :3] @ Rotation.from_rotvec(fraction * delta).as_matrix(),
                           (1 - fraction) * a[:3, 3] + fraction * b[:3, 3])
            if same_neighborhood(matrix(current["R"], current["t"]), prior, .020, 30.):
                continue
            identity_observation = current["observations"][0]
            claimed = set() if other[index] is None else set(map(id, other[index]["observations"]))
            candidates = [identity_observation]
            for row in shared_frames[index]:
                tag = row["tag_id"]
                if (id(row) not in claimed and tag in points[side]
                        and reprojection_error(row, cameras, prior[:3, :3], prior[:3, 3], points[side][tag])
                        <= 2 * max_error):
                    candidates.append(row)
            fit = fit_rigid_detections(candidates, cameras, points[side], sizes[side], alignments[side],
                                       prior, max_error, prior_only=True)
            if (fit is not None and fit["n_views"] >= 2
                    and any(row is identity_observation for row in fit["observations"])
                    and same_neighborhood(matrix(fit["R"], fit["t"]), prior, .020, 30.)):
                poses[index] = fit
                reports[side]["monocular_refit_frames"].append(index)
            else:
                poses[index] = None
                reports[side]["monocular_rejected_frames"].append(index)
    return reports


def associate_grippers(candidate_frames, groups, cameras, timestamps, args, *, serial=None):
    """Calibrate on the private IDs, then associate through the clip in both directions."""
    identities = {side: gripper_identity(side, ids) for side, ids in groups.items()}
    shared = sorted({tag for side, ids in groups.items() for tag in ids if tag != identities[side]})
    shared_frames = [[row for frame in frames for row in frame]
                     for frames in zip(*(candidate_frames[tag] for tag in shared))]
    count = len(shared_frames)
    times = (timestamps[:count] - timestamps[0]) * 1e-6
    side_specific = set(groups["left"]).isdisjoint(groups["right"])
    calibrated = {side: calibrate_gripper(identities[side], ids, candidate_frames, cameras, args.tagsizes[side], args,
                                          side_specific=side_specific)
                  for side, ids in groups.items()}
    reject_overlapping_calibrations(calibrated, args)
    refinement = {}
    if getattr(args, "validated_layout", None):
        from validate_ego_layout import apply_validated_layouts
        apply_validated_layouts(args, groups, calibrated)
    elif side_specific and (getattr(args, "refine_layout", False) or
                            (getattr(args, "family", None) == "tag36h11"
                             and all(size == .032 for size in args.tagsizes.values()))):
        from ego_layout_refinement import check_layouts

        refinement = check_layouts(calibrated, groups, candidate_frames, cameras, serial,
                                   args.tagsizes, args.max_reprojection, getattr(args, "refine_layout", False))
    anchors = {side: result[1] for side, result in calibrated.items()}
    offsets = {side: result[2] for side, result in calibrated.items()}
    points = {}
    for side, transforms in offsets.items():
        corners = object_points(args.tagsizes[side])
        points[side] = {tag: corners @ T[:3, :3].T + T[:3, 3] for tag, T in transforms.items()}
    anchored_alignments = {side: {"T_reference_tag": transforms} for side, transforms in offsets.items()}
    scan_args = (shared_frames, anchors, points, anchored_alignments, args.tagsizes, cameras, times,
                 args.max_reprojection)
    print("Associating shared gripper tags forward and backward", flush=True)
    forward, forward_conflicts = scan_direction(range(count), *scan_args)
    backward, backward_conflicts = scan_direction(range(count - 1, -1, -1), *scan_args)
    resolved = {side: [] for side in groups}
    ambiguous_frames = {side: [] for side in groups}
    for frame in range(count):
        fitted, ambiguous = reconcile_frame(frame, forward, backward, forward_conflicts, backward_conflicts, anchors)
        for side, fit in fitted.items():
            resolved[side].append(fit)
        for side in ambiguous:
            ambiguous_frames[side].append(frame)
    rechecked = recheck_monocular_spikes(resolved, shared_frames, points, anchored_alignments,
                                       args.tagsizes, cameras, times, args.max_reprojection)
    if side_specific:
        for side, ids in groups.items():
            joint = recheck_side_specific_poses(
                resolved[side], candidate_frames, offsets[side], ids[0], cameras, args.tagsizes[side],
                times, args.max_reprojection)
            accepted = {entry["frame"] for entry in joint["side_specific_refits"]}
            ambiguous_frames[side] = [i for i in ambiguous_frames[side] if i not in accepted]
            rejected = rechecked[side]["monocular_rejected_frames"]
            rechecked[side]["monocular_rejected_frames"] = [i for i in rejected if i not in accepted]
            rechecked[side].update(joint)
    results = {}
    for side, ids in groups.items():
        results[side] = build_results(ids, calibrated[side], resolved[side], ambiguous_frames[side],
                                      timestamps[:count], times, args.cutoff, rechecked[side])
        if side in refinement:
            results[side][1]["layout_refinement"] = refinement[side]
    return results


def build_results(ids, calibration, fitted, ambiguous_frames, timestamps, times, cutoff, rechecked):
    identity, anchors, offsets, evidence = calibration
    reference = ids[0]
    ref_offset = offsets.get(reference)
    available = ref_offset is not None and any(anchors)
    transforms = {str(reference): np.eye(4).tolist()}
    if available:
        inverse = np.linalg.inv(ref_offset)
        transforms.update({str(tag): (inverse @ pose).tolist() for tag, pose in offsets.items() if tag != reference})
    alignment = {"reference_tag_id": reference, "reference_available": available,
                 "identity_tag_id": identity, "identity_confirmed": any(anchors),
                 "shared_tag_ids": sorted(tag for tag in ids if tag != identity),
                 "assumption": "One gripper per side, with fixed tag poses calibrated from its private ID.",
                 "transform_convention": "p_reference = T_reference_tag @ p_tag",
                 "T_reference_tag": transforms,
                 "unaligned_tag_ids": [tag for tag in ids if str(tag) not in transforms],
                 "candidate_calibrations": list(evidence.values())}
    selected = {tag: [[] for _ in timestamps] for tag in ids}
    results = []
    state = AdaptiveFilter(cutoff)
    for i, fit in enumerate(fitted):
        row = {"frame": i, "timestamp_us": int(timestamps[i]), "time_s": float(times[i]),
               "status": "lost", "n_valid_tags": 0, "source_tag_ids": []}
        if available and fit is not None:
            pose = matrix(fit["R"], fit["t"]) @ ref_offset
            R, t = pose[:3, :3], pose[:3, 3]
            filtered_R, filtered_t = state.update(R, t, times[i])
            observations = fit["observations"]
            tags = sorted({hit["tag_id"] for hit in observations})
            row.update(status="measured", R=R, t=t, filtered_R=filtered_R, filtered_t=filtered_t,
                       source_tag_ids=tags, n_valid_tags=len(tags), source_rms=fit["source_rms"],
                       n_views=len({hit["camera"] for hit in observations}))
            for hit in observations:
                selected[hit["tag_id"]][i].append(hit)
        results.append(row)
    report = {"identity_tag_id": identity, "identity_observed_frames": sum(pose is not None for pose in anchors),
              "ambiguous_frames": ambiguous_frames,
              "selected_observations": sum(len(rows) for frames in selected.values() for rows in frames),
              **rechecked}
    return selected, alignment, report, results

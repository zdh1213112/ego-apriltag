"""Four-camera registration of moving tag faces in bounded tracking gaps."""

from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from ego_blurred_faces import smear_pattern, visible_face
from ego_bracket_images import face_points
from ego_exposure_recovery import exposures
from ego_photometric_pose import crop_faces
from ego_pattern_recovery import NATIVE_ORDER, PatternDecoder
from ego_turn_refit import pose_difference, predict_pose
from track_ego_apriltag import STREAMS, matched_frame_indices, read_matched_frames


# Four template pixels per cell, one white cell around the eight black/data cells.
SQUARE = np.float32([[3.5, 3.5], [35.5, 3.5], [35.5, 35.5], [3.5, 35.5]])
GRID = np.stack(np.meshgrid(np.arange(1, 39, 2), np.arange(1, 39, 2)), axis=-1).reshape(-1, 2)
U, V = GRID.T


def templates(ids):
    decoder = PatternDecoder("tag36h11", sorted(ids))
    return {label: cv2.resize(image, (40, 40), interpolation=cv2.INTER_AREA)
            for label, image in zip(decoder.labels, decoder.templates)}


def advance(pose, delta):
    out = pose.copy()
    out[:3, 3] += delta[:3]*.001
    out[:3, :3] = Rotation.from_rotvec(delta[3:]*.01).as_matrix() @ pose[:3, :3]
    return out


def project(cam, pose, points, origin):
    """KB projection and differential w.r.t. translation (mm) and rotation (centiradians)."""
    arm = points @ pose[:3, :3].T
    xyz = (arm+pose[:3, 3]) @ cam.R.T+cam.t
    probes = np.vstack([np.zeros(3), cam.R.T*1.e-6])
    uv = cam.project(xyz[:, None]+probes)
    jac = (uv[:, 1:]-uv[:, :1]).transpose(0, 2, 1)*1000
    return uv[:, 0]-origin-.5, np.concatenate([jac, 10*np.cross(arm[:, None], jac)], axis=-1)


def model(image, displacement):
    return cv2.GaussianBlur(smear_pattern(image, displacement), (5, 5), .85)


def observations(window, crops, cameras, points, bank, period, radius):
    """Search for each printed face in its local plane, not along the interpolated path."""
    result = {}
    for name, (image, origin, duration) in crops.items():
        cam = cameras[name]
        for tag, corners in points.items():
            local = corners[NATIVE_ORDER]
            moving = local @ window[:, :3, :3].transpose(0, 2, 1)+window[:, None, :3, 3]
            pixels = cam.project(moving @ cam.R.T+cam.t)-origin-.5
            quad = np.float32(pixels[1])
            if not visible_face(quad, image.shape):
                continue
            warp = cv2.getPerspectiveTransform(quad, SQUARE)
            warp[:2] += radius*warp[2]
            tile = cv2.warpPerspective(image, warp, (40+2*radius,)*2)
            centers = cv2.perspectiveTransform(pixels.mean(1)[None], warp)[0]
            velocity = (centers[2]-centers[0])*.5
            if not np.isfinite(velocity).all() or np.linalg.norm(velocity) > 110:
                continue
            # Without timing metadata choose the smear by image evidence only.
            fractions = [duration/period] if duration else [.2, .4, .6, .8, 1.]
            best = .63
            for fraction in fractions:
                smear = velocity*fraction
                if np.linalg.norm(smear) > 46:
                    continue
                pattern = model(bank[tag, 0], smear)
                response = cv2.matchTemplate(tile, pattern, cv2.TM_CCOEFF_NORMED)
                _, score, _, peak = cv2.minMaxLoc(response)
                if not np.isfinite(score) or score <= best or 0 in peak or 2*radius in peak:
                    continue
                best = score
                target = cv2.perspectiveTransform(np.float32([[np.array(peak)+19.5]]),
                                                   np.linalg.inv(warp))[0, 0]
                result[name, tag] = (cam, image, origin, local, pattern, target, score, smear)
    return result


def supported(hits):
    return (len({name for name, _ in hits}) >= 3 and
            sum(sum(t == tag for _, t in hits) >= 2 for tag in {t for _, t in hits}) >= 2)


def initialize(pose, hits):
    """Iteratively triangulate matched face centres before dense alignment."""
    for _ in range(6):
        normal, rhs = np.diag([.01]*3+[.18]*3), np.zeros(6)
        for cam, _, origin, local, _, target, score, _ in hits.values():
            uv, jac = project(cam, pose, local.mean(0)[None], origin)
            err = target-uv[0]
            wt = score**4 / np.sqrt(1+err@err/4)
            normal += wt*jac[0].T@jac[0]
            rhs += wt*jac[0].T@err
        step = np.linalg.solve(normal, rhs)
        pose = advance(pose, step)
        if np.linalg.norm(step) < .02:
            break
    return pose


def standard(x):
    return (x-x.mean()) / max(x.std(), 5.)


def pixel_terms(pose, hits):
    """Linearize normalized photometric errors in the original, distorted camera images."""
    terms = {}
    for key, (cam, image, origin, corners, pattern, _, _, _) in hits.items():
        a, b, _, d = corners
        local = a+(GRID[:, :1]-3.5)*(b-a)/32+(GRID[:, 1:]-3.5)*(d-a)/32
        uv, jac = project(cam, pose, local, origin)
        if not np.isfinite(uv).all() or (uv < 1).any() or (uv > np.array(image.shape[::-1])-2).any():
            continue
        coords = np.float32(uv[:, None]+np.array([[0, 0], [.6, 0], [-.6, 0], [0, .6], [0, -.6]]))
        samples = cv2.remap(image, coords, None, cv2.INTER_LINEAR).astype(float)
        values = samples[:, 0]
        if values.std() < 10:
            continue
        z, target = standard(values), standard(pattern[V, U].astype(float))
        corr = float(np.mean(z*target))
        if corr < .36:
            continue
        grad = (samples[:, 1::2]-samples[:, 2::2])/1.2
        design = np.einsum('ij,ijk->ik', grad, jac)/values.std()
        design -= design.mean(0)
        design -= z[:, None]*(z@design/len(z))
        residual = target-z
        weighted = design.T*(corr**2/np.sqrt(1+(residual/.65)**2))
        terms[key] = (weighted@design, weighted@residual, corr, z)
    return terms


def system(poses, terms):
    """Combine dense multi-camera normal blocks and a robust acceleration penalty."""
    n = len(terms)
    step = np.diff(poses[:, :3, 3], axis=0)*1000
    angular = Rotation.from_matrix(poses[1:, :3, :3]@poses[:-1, :3, :3].transpose(0, 2, 1)).as_rotvec()*100
    acceleration = np.diff(np.column_stack([step, angular]), axis=0)
    design = np.kron(np.diff(np.eye(n+2), n=2, axis=0)[:, 1:-1], np.eye(6))
    weights = 1.5/(1+(acceleration/5)**2)
    lhs = (design.T*weights.ravel())@design
    rhs = -design.T@(weights*acceleration).ravel()
    for j, faces in enumerate(terms):
        s = slice(6*j, 6*j+6)
        lhs[s, s] += np.eye(6)*.1 + sum(t[0] for t in faces.values())
        rhs[s] += sum(t[1] for t in faces.values())
    return lhs, rhs


def coupled_step(poses, terms):
    return np.linalg.solve(*system(poses, terms)).reshape(-1, 6)


def fit_window(seeds, images, cameras, points, bank, period):
    """Solve all missing exposures together, keeping the two measured ends fixed."""
    poses = seeds.copy()
    for j, crops in enumerate(images, 1):
        hits = observations(seeds[j-1:j+2], crops, cameras, points, bank, period, 40)
        if not supported(hits):
            return None
        poses[j] = initialize(poses[j], hits)
    for iteration in range(9):
        if iteration in (0, 4, 8):
            groups = [observations(poses[i-1:i+2], c, cameras, points, bank, period, 7)
                      for i, c in enumerate(images, 1)]
        terms = [pixel_terms(p, g) for p, g in zip(poses[1:-1], groups)]
        if not all(map(supported, terms)):
            return None
        update = coupled_step(poses, terms)
        if not np.isfinite(update).all():
            return None
        if iteration == 8:
            break
        for i, dx in enumerate(update, 1):
            poses[i] = advance(poses[i], dx)
    # Only remove observations on subsequent passes. A newly inconsistent face
    # must not contribute to another camera's accepted pose.
    for _ in range(3):
        selected = [{k: g[k] for k, value in frame.items() if identified(k, g[k], value, bank)}
                    for g, frame in zip(groups, terms)]
        if not all(map(supported, selected)):
            return None
        if all(g.keys() == v.keys() for g, v in zip(groups, selected)):
            return poses, selected, terms
        groups = selected
        for _ in range(3):
            terms = [pixel_terms(p, g) for p, g in zip(poses[1:-1], groups)]
            if not all(map(supported, terms)):
                return None
            for i, dx in enumerate(coupled_step(poses, terms), 1):
                poses[i] = advance(poses[i], dx)
        terms = [pixel_terms(p, g) for p, g in zip(poses[1:-1], groups)]
    return None


def identified(key, patch, term, bank):
    """Require a unique ID and printed orientation using the data area alone."""
    if term[2] < .74:
        return False
    core = (U >= 8) & (U < 32) & (V >= 8) & (V < 32)
    observed = term[3][core]
    observed = (observed-observed.mean())/max(.12, observed.std())
    smear = patch[-1]

    def score(pattern):
        return np.mean(standard(pattern[V[core], U[core]].astype(float))*observed)

    actual = score(patch[4])
    return actual >= .56 and all(actual-score(model(p, smear)) >= .10
                                 for label, p in bank.items() if label != (key[1], 0))


def check_frame(poses, groups, terms, index, max_error):
    """Remove one camera or face from this exposure and re-solve the linearized window."""
    pose, patches, obs = poses[index+1], groups[index], terms[index]
    lhs, rhs = system(poses, terms)
    sl = slice(6*index, 6*index+6)
    worst = np.zeros((2, 3))
    for field in (0, 1):
        for holdout in {k[field] for k in obs}:
            h, b = lhs.copy(), rhs.copy()
            held = {k for k in obs if k[field] == holdout}
            remaining = obs.keys()-held
            if len({k[0] for k in remaining}) < 2:
                return None
            for k in held:
                h[sl, sl] -= obs[k][0]
                b[sl] -= obs[k][1]
            update = np.linalg.solve(h, b)[sl]
            if not np.isfinite(update).all():
                return None
            candidate = advance(pose, update)
            mm, deg = pose_difference(pose, candidate)
            if mm > 2. or deg > 2.:
                return None
            for key in held:
                cam, _, origin, local = patches[key][:4]
                before, after = [project(cam, p, local, origin)[0] for p in (pose, candidate)]
                px = np.sqrt(np.mean(np.sum((before-after)**2, axis=1)))
                if px > min(1.5, max_error):
                    return None
                check = pixel_terms(candidate, {key: patches[key]})
                if key not in check or check[key][2] < .70:
                    return None
                worst[field] = np.maximum(worst[field], [mm, deg, px])
    return dict(source_tag_ids=sorted({k[1] for k in obs}), n_views=len({k[0] for k in obs}),
                image_patches=len(obs), min_correlation=min(t[2] for t in obs.values()),
                camera_holdout_mm_deg_px=worst[0].tolist(), tag_holdout_mm_deg_px=worst[1].tolist())


def windows(poses, stamps, status, excluded):
    """Bound the search by two visual anchors. Never rely on interpolated anchors."""
    valid = np.flatnonzero(np.isin(status, ["measured", "flow_only"]))
    if len(valid) < 2:
        return
    dt = np.diff(stamps)
    cadence = np.median(dt)
    for a, b in zip(valid, valid[1:]):
        if (not 1 < b-a <= 13 or stamps[b]-stamps[a] > 450000 or
                not excluded.isdisjoint(range(a, b+1)) or np.any(dt[a:b] <= 0) or
                np.max(np.abs(dt[a:b]-cadence)) > .05*cadence or
                not np.isfinite(poses[[a, b]]).all() or
                not np.all(status[a+1:b] == "lost")):
            continue
        initial = [predict_pose(poses, stamps, a, b, i) for i in range(a+1, b)]
        yield int(a), int(b), np.stack([poses[a], *initial, poses[b]])


def solve_gap(seeds, images, cameras, points, bank, period, max_error):
    if not images or len(seeds) != len(images)+2 or any(len(frame) < 3 for frame in images):
        return {}
    solution = fit_window(seeds, images, cameras, points, bank, period)
    if solution is None:
        return {}
    poses, groups, terms = solution
    accepted = {}
    for j, pose in enumerate(poses[1:-1]):
        check = check_frame(poses, groups, terms, j, max_error)
        if check is None:
            continue
        check["blur_length_template_px"] = {f"{name}/{tag}": float(np.linalg.norm(patch[-1]))
                                            for (name, tag), patch in groups[j].items()}
        check["exposure_us"] = {name: int(frame[2]) or None for name, frame in images[j].items()}
        check["seed_difference_mm_deg"] = list(pose_difference(seeds[j+1], pose))
        accepted[j+1] = pose, check
    return accepted


def recover_direct_windows(rows, tracking, layout, context, all_ids, excluded, sync_us, max_error):
    """Recover only bounded holes in the final track. Existing poses are read-only."""
    metadata, cameras, times = context
    if not (layout.get("reference_available") and layout.get("identity_confirmed")
            and tracking["family"] == "tag36h11" and tracking["tagsize_m"] == .032):
        return {}
    stamps = np.array([r["timestamp_us"] for r in rows], dtype=np.int64)
    status = np.array([r["status"] for r in rows])
    if not np.array_equal(stamps, times["cam_0"][:len(rows)]):
        raise ValueError("Direct window timestamps differ from recording")
    poses = np.full((len(rows), 4, 4), np.nan)
    for i in np.flatnonzero(np.isin(status, ("measured", "flow_only"))):
        poses[i] = np.eye(4)
        poses[i, :3, :3], poses[i, :3, 3] = rows[i]["filtered_R"], rows[i]["filtered_t"]
    blocked = set(excluded).union(i for i, r in enumerate(rows) if r.get("layout_variant") == "validated")
    runs = list(windows(poses, stamps, status, blocked))
    if not runs:
        return {}
    points = face_points(layout, tracking["tagsize_m"])[1]
    bank = templates(set(all_ids) | points.keys())
    recording = Path(tracking["recording"])
    timing = exposures(recording, metadata)
    period = np.median(np.diff(stamps))
    accepted = {}
    # Bound memory even when an entire recording has many short gaps.
    for start in range(0, len(runs), 8):
        batch = runs[start:start+8]
        guides = {i: seeds[i-a] for a, b, seeds in batch for i in range(a+1, b)}
        indices = sorted(guides)
        images = {i: {} for i in indices}
        for name, stream in STREAMS.items():
            frames = matched_frame_indices(stamps[indices], times[name], sync_us)
            capture = cv2.VideoCapture(str(recording / metadata["files"]["video_"+stream]))
            try:
                for i, index, frame in zip(indices, frames, read_matched_frames(capture, frames, name)):
                    if frame is None:
                        continue
                    stamp = times[name][index]
                    sample = timing[name].get(stamp)
                    if timing[name] and not sample:
                        continue
                    crop = crop_faces(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cameras[name], guides[i], points)
                    if crop is not None:
                        images[i][name] = (*crop, sample[1] if sample else 0)
            finally:
                capture.release()
        for a, b, seeds in batch:
            patches = [images[i] for i in range(a+1, b)]
            found = solve_gap(seeds, patches, cameras, points, bank, period, max_error)
            for j, (pose, info) in found.items():
                tags = info["source_tag_ids"]
                rows[a+j].update(status="flow_only", pose_source="direct_window", source_tag_ids=tags,
                                 n_valid_tags=len(tags), n_views=info["n_views"], source_rms=np.nan,
                                 R=pose[:3, :3], t=pose[:3, 3], filtered_R=pose[:3, :3], filtered_t=pose[:3, 3])
                accepted[a+j] = dict(info, guide_frames=[a, b])
    return accepted

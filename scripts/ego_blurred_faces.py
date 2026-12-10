"""Localize a moving AprilTag face by matching its printed pattern in the original exposure."""

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from ego_pattern_recovery import NATIVE_ORDER, PatternDecoder
from track_ego_apriltag import (
    STREAMS, PoseProjectionProblem, look_at, matched_frame_indices, matrix, object_points,
    project_pose, read_matched_frames, rigid_fit, triangulate,
)

# Canonical pixels in an image with ten cells per edge, including the white surround.
SIZE = 60
SQUARE = np.float32([[5.5, 5.5], [53.5, 5.5], [53.5, 53.5], [5.5, 53.5]])
CENTERS = np.float32(np.stack(np.meshgrid(np.arange(2, 8)*6+2.5, np.arange(2, 8)*6+2.5), axis=-1))
GRID = np.float32(np.stack(np.meshgrid(np.linspace(7, 52, 7), np.linspace(7, 52, 7)), axis=-1)).reshape(-1, 1, 2)
ECC_MASK = np.zeros((SIZE, SIZE), np.uint8)
ECC_MASK[2:-2, 2:-2] = 255


def warp_points(points, transform):
    return cv2.perspectiveTransform(np.ascontiguousarray(points, dtype=np.float32).reshape(-1, 1, 2),
                                    transform)[:, 0]


def visible_face(quad, shape):
    sides = np.linalg.norm(quad - np.roll(quad, 1, axis=0), axis=1)
    return (np.isfinite(quad).all() and cv2.isContourConvex(quad) and
            cv2.contourArea(quad, oriented=True) >= 120 and
            sides.min() >= 6 and sides.max() <= 220 and
            np.all(quad >= 5) and np.all(quad < np.array(shape[::-1])-5))


def track_quad(previous, current, quad, velocity):
    """Propagate a search window with an affine fit to bidirectionally tracked interior pixels."""
    low = np.maximum(np.floor(quad.min(0)).astype(int)-45, 0)
    high = np.minimum(np.ceil(quad.max(0)).astype(int)+46, current.shape[::-1])
    x, y = low
    right, bottom = high
    a, b = previous[y:bottom, x:right], current[y:bottom, x:right]
    if min(a.shape, default=0) < 21:
        return None
    H = cv2.getPerspectiveTransform(SQUARE, quad)
    src = (warp_points(GRID, H)-low).astype(np.float32)[:, None]
    guess = np.ascontiguousarray(src + np.float32(velocity))
    opt = dict(winSize=(17, 17), maxLevel=2, criteria=(3, 18, .03), flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    dst, good, _ = cv2.calcOpticalFlowPyrLK(a, b, src, guess, **opt)
    if dst is None:
        return None
    back, rev, _ = cv2.calcOpticalFlowPyrLK(b, a, dst, src.copy(), **opt)
    if back is None:
        return None
    keep = good.ravel().astype(bool) & rev.ravel().astype(bool) & (np.linalg.norm((back-src)[:, 0], axis=1) <= 1.4)
    if keep.sum() < 8:
        return None
    affine, inlier = cv2.estimateAffine2D(src[keep], dst[keep], method=cv2.RANSAC, ransacReprojThreshold=1.25)
    if affine is None or inlier.sum() < 8:
        return None
    area = cv2.contourArea(cv2.convexHull(src[keep][inlier.ravel().astype(bool)]))
    if area < .22*cv2.contourArea(quad):
        return None
    stretch = np.linalg.svd(affine[:, :2], compute_uv=False)
    if stretch.min() < .65 or stretch.max() > 1.5 or np.linalg.det(affine[:, :2]) <= 0:
        return None
    return ((quad-low) @ affine[:, :2].T + affine[:, 2] + low).astype(np.float32)


def smear_pattern(pattern, displacement):
    length = float(np.linalg.norm(displacement))
    if length < 1.:
        return pattern
    radius = min(24, int(np.ceil(length/2))+1)
    mid = np.array([radius, radius], float)
    delta = displacement * min(.5, (radius-1)/length)
    kernel = np.zeros((2*radius+1, 2*radius+1), np.uint8)
    cv2.line(kernel, tuple(np.rint(16*(mid-delta)).astype(int)), tuple(np.rint(16*(mid+delta)).astype(int)),
             255, 1, cv2.LINE_AA, shift=4)
    weights = kernel.astype(np.float32)/float(kernel.sum())
    return cv2.filter2D(pattern, -1, weights, borderType=cv2.BORDER_REPLICATE)


def correlation(a, b):
    a = a.astype(np.float32).ravel()
    b = b.astype(np.float32).ravel()
    a -= a.mean()
    b -= b.mean()
    return float(np.dot(a, b)/max(float(np.linalg.norm(a)*np.linalg.norm(b)), 1.e-6))


class BlurredFaces:
    def __init__(self, family, tag_ids):
        decoder = PatternDecoder(family, tag_ids)
        self.patterns = {tag: cv2.resize(decoder.templates[i], (SIZE, SIZE), interpolation=cv2.INTER_AREA)
                         for i, (tag, rotation) in enumerate(decoder.labels) if rotation == 0}
        codes = decoder.codes.astype(np.float32).reshape(-1, 36)
        codes -= codes.mean(axis=1, keepdims=True)
        self.codes = codes / np.linalg.norm(codes, axis=1, keepdims=True)
        self.labels = decoder.labels

    def locate(self, image, tag, quad, movement):
        """Fit a symmetric line exposure, and independently check the interior cell identity."""
        H = cv2.getPerspectiveTransform(SQUARE, quad)
        center = quad.mean(axis=0)
        canonical = warp_points([center, center+movement], np.linalg.inv(H))
        displacement = canonical[1]-canonical[0]
        if not np.isfinite(displacement).all() or np.linalg.norm(displacement) > 85:
            return None
        tile = cv2.warpPerspective(image, H, (SIZE, SIZE), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        pattern = self.patterns[tag]
        # Estimate an effective exposure length from the image. Recording profiles without
        # exposure metadata can therefore use the same estimator.
        best = None
        for fraction in (0., .45, .90):
            model = smear_pattern(pattern, displacement*fraction)
            costs = cv2.matchTemplate(tile, model[7:-7, 7:-7], cv2.TM_CCOEFF_NORMED)
            _, score, _, location = cv2.minMaxLoc(costs)
            if best is None or score > best[0]:
                best = score, location, model
        score, (x, y), model = best
        if score < .50:
            return None
        affine = np.float32([[1, 0, x-7], [0, 1, y-7]])
        try:
            score, affine = cv2.findTransformECC(model, tile, affine, cv2.MOTION_AFFINE,
                                                  (3, 24, .00015), ECC_MASK, 3)
        except cv2.error:
            return None
        if not np.isfinite(score) or score < .76:
            return None
        H_final = H @ np.vstack((affine, [0., 0., 1.]))
        refined = warp_points(SQUARE, H_final)
        if not visible_face(refined, image.shape) or np.max(np.linalg.norm(refined-quad, axis=1)) > .30*np.sqrt(cv2.contourArea(quad)):
            return None
        aligned = cv2.warpPerspective(image, H_final, (SIZE, SIZE), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        interior = np.s_[12:48, 12:48]
        core = correlation(aligned[interior], model[interior])
        samples = cv2.remap(aligned, CENTERS, None, cv2.INTER_LINEAR).astype(np.float32).ravel()
        if samples.std() < 10 or core < .72:
            return None
        samples -= samples.mean()
        scores = self.codes @ (samples / np.linalg.norm(samples))
        k = self.labels.index((tag, 0))
        margin = float(scores[k] - np.max(np.delete(scores, k)))
        if scores[k] < .48 or margin < .09:
            return None
        return refined, dict(core=core, identity_margin=margin, registration=float(score))

    def walk(self, images, frames, tag, seed, reads, history):
        """Use fresh native reads when available; require fresh image evidence for every output."""
        out = {}
        previous, state, velocity, unsupported = history.get(tag, (None, None, np.zeros(2, np.float32), 0))
        for index in frames:
            native = reads.get(index)
            q = None
            if state is not None and previous is not None and visible_face(state, previous.shape):
                q = track_quad(previous, images[index], state, velocity)
                if q is None:
                    q = state + velocity
            if native is not None:
                q = np.float32(native)[NATIVE_ORDER]-.5
            if q is None and index in seed:
                q = np.float32(seed[index])[NATIVE_ORDER]-.5
            if q is None or not visible_face(q, images[index].shape):
                state, previous = None, None
                velocity[:] = 0
                continue
            shift = q.mean(0)-state.mean(0) if state is not None else velocity
            fit = self.locate(images[index], tag, q, shift)
            if fit is not None:
                q, quality = fit
                out[index] = dict(corners=(q[NATIVE_ORDER]+.5).tolist(), **quality)
            unsupported = 0 if fit is not None or native is not None else unsupported+1
            if state is not None:
                velocity = np.clip(q.mean(0)-state.mean(0), -60., 60.)
            previous, state = (images[index], q) if unsupported <= 3 else (None, None)
        history[tag] = previous, state, velocity, unsupported
        return out


def collect_view(camera, capture, frame_indices, timestamps, statuses, poses, points, native, matcher,
                 *, anchor_observations=None):
    """Search in both temporal directions through each gap, anchored to decoded faces or visible poses."""
    accepted = {}
    measured = np.flatnonzero(statuses == 'measured')
    if not len(measured):
        return accepted
    lost = np.flatnonzero((statuses == 'lost') & (np.arange(len(statuses)) > measured[0]))
    if not len(lost):
        return accepted
    breaks = np.flatnonzero(np.diff(lost) != 1)+1
    max_step = min(.1, 1.6 * np.median(np.diff(timestamps))*1.e-6)
    for gap in np.split(lost, breaks):
        if not len(gap):
            continue
        first, last = int(gap[0]), int(gap[-1])
        padding = 4 if anchor_observations is not None else 2
        ids = np.arange(max(0, first - padding), min(len(statuses), last + padding + 1))
        matched = ids[frame_indices[ids] >= 0]
        split = ((np.diff(matched) != 1) | (np.diff(frame_indices[matched]) != 1)
                 | (np.diff(timestamps[matched]) * 1.e-6 > max_step))
        for seq in np.split(matched, np.flatnonzero(split) + 1):
            if not len(seq):
                continue
            seeds = {tag: {i: project_pose(camera, poses[i, :3, :3], poses[i, :3, 3], xyz)
                           for i in seq if statuses[i] in ('measured', 'flow_only')}
                     for tag, xyz in points.items()}
            tags = [tag for tag in points if seeds[tag] or any(i in native[tag] for i in seq)]
            if not tags:
                continue
            paths = [{tag: {} for tag in tags} for _ in range(2)]
            blocks = [seq[i:i + 80] for i in range(0, len(seq), 80)]
            images = None
            for direction, step in enumerate((1, -1)):
                history = {}
                for block in blocks[::step]:
                    # Keep tracking state through block boundaries in both directions.
                    # Short gaps can reuse the very same pixels for the reverse pass.
                    if len(blocks) > 1 or images is None:
                        images = {i: cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for i, frame in
                                  zip(block, read_matched_frames(capture, frame_indices[block], camera.id))}
                    for tag in tags:
                        found = matcher.walk(images, block[::step], tag, seeds[tag], native[tag], history)
                        paths[direction][tag].update(found)
            for tag in tags:
                forward, backward = (path[tag] for path in paths)
                for i in sorted(forward.keys() | backward.keys()):
                    in_gap = first <= i <= last
                    if not in_gap and (anchor_observations is None or statuses[i] not in ('measured', 'flow_only')):
                        continue
                    pair = [direction[i] for direction in (forward, backward) if i in direction]
                    corners = np.array([v['corners'] for v in pair])
                    if len(pair) == 2 and np.sqrt(np.mean((corners[0] - corners[1])**2)) > 1.25:
                        continue
                    hit = dict(
                        tag_id=tag, camera=camera.id, corners=np.mean(corners, axis=0).tolist(),
                        directions=len(pair), core=min(v['core'] for v in pair),
                        margin=min(v['identity_margin'] for v in pair),
                        registration=min(v['registration'] for v in pair))
                    if in_gap:
                        accepted.setdefault(int(i), []).append(hit)
                    else:
                        by_tag = anchor_observations.setdefault(int(i), {})
                        previous = by_tag.get(tag)
                        if previous is None or (hit['directions'], hit['core']) > (previous['directions'], previous['core']):
                            by_tag[tag] = hit
    return accepted


def stereo_seed(hits, cameras, offsets, size):
    candidates = []
    for tag in sorted({h['tag_id'] for h in hits}):
        group = [h for h in hits if h['tag_id'] == tag]
        if len(group) < 2:
            continue
        try:
            xyz = triangulate(group, cameras)
        except (ValueError, np.linalg.LinAlgError):
            continue
        edges = np.abs(np.linalg.norm(xyz-np.roll(xyz, 1, axis=0), axis=1)/size-1)
        rays = np.array([xyz.mean(0)-cameras[h['camera']].center for h in group])
        rays /= np.linalg.norm(rays, axis=1)[:, None]
        if (not np.isfinite(edges).all() or np.median(edges) > .12 or edges.max() > .24
                or np.min(np.abs(rays @ rays.T)) > np.cos(np.deg2rad(5))):
            continue
        R, t = rigid_fit(object_points(size), xyz)
        T = matrix(R, t) @ np.linalg.inv(offsets[tag])
        candidates.append((len(group), -np.median(edges), T))
    return max(candidates, key=lambda item: item[:2])[2] if candidates else None


def fit_corners(hits, cameras, points, initial):
    residual = PoseProjectionProblem(hits, cameras, points, weighted=False)
    seed = np.r_[Rotation.from_matrix(initial[:3, :3]).as_rotvec(), initial[:3, 3]]
    fit = least_squares(residual.residual, seed, jac=residual.jacobian, loss='soft_l1',
                        f_scale=.8, max_nfev=28)
    if not fit.success or not np.isfinite(fit.x).all():
        return None
    T = matrix(Rotation.from_rotvec(fit.x[:3]).as_matrix(), fit.x[3:])
    return T, np.sqrt(np.mean(residual.residual(fit.x).reshape(-1, 8)**2, axis=1))


def multitag_seed(hits, cameras, points):
    """Initialize from a nonplanar set of printed faces in one of the retained views."""
    best = None
    for name in sorted({h['camera'] for h in hits}):
        group = [h for h in hits if h['camera'] == name]
        if len({h['tag_id'] for h in group}) < 2:
            continue
        xyz = np.concatenate([points[h['tag_id']] for h in group])
        if not np.isfinite(xyz).all():
            continue
        spread = np.linalg.svd(xyz - xyz.mean(0), compute_uv=False)
        if spread[0] <= 0 or spread[-1] < .05 * spread[0]:
            continue
        camera = cameras[name]
        rays = camera.unproject(np.concatenate([h['corners'] for h in group]))
        direction = rays.mean(0)
        if not np.isfinite(rays).all() or np.linalg.norm(direction) < 1e-8:
            continue
        virtual = look_at(direction)
        rays = rays @ virtual.T
        if np.any(rays[:, 2] <= .1):
            continue
        uv = np.ascontiguousarray(rays[:, :2] / rays[:, 2:])
        try:
            ok, rv, tv = cv2.solvePnP(xyz, uv, np.eye(3), None, flags=cv2.SOLVEPNP_SQPNP)
        except cv2.error:
            continue
        if not ok:
            continue
        rotation = cv2.Rodrigues(rv)[0]
        if np.any((xyz @ rotation.T + tv.ravel())[:, 2] <= 0):
            continue
        pose = matrix(camera.R.T @ virtual.T @ rotation,
                      camera.R.T @ (virtual.T @ tv.ravel() - camera.t))
        errors = [project_pose(cameras[h['camera']], pose[:3,:3], pose[:3,3], points[h['tag_id']]) - h['corners']
                  for h in hits]
        rms = np.sqrt(np.mean(np.square(errors)))
        if np.isfinite(rms) and (best is None or rms < best[0]):
            best = rms, pose
    return None if best is None else best[1]


def verified_pose(rows, cameras, points, offsets, reference, size, max_error=2.5, *, allow_multitag_seed=False):
    hits = [dict(h, corners=np.asarray(h['corners']), source='blurred_face') for h in rows
            if h['core'] >= .76 and h['margin'] >= .12]
    views = {h['camera'] for h in hits}
    tags = {h['tag_id'] for h in hits}
    bidirectional_views = {h['camera'] for h in hits if h['directions'] == 2}
    if (len({(h['camera'], h['tag_id']) for h in hits}) != len(hits) or len(bidirectional_views) < 2
            or (len(tags) == 1 and (tags != {reference} or len(views) < 3))):
        return None
    used_multitag = False
    def initialize(group):
        nonlocal used_multitag
        seed = stereo_seed(group, cameras, offsets, size)
        if seed is None and allow_multitag_seed:
            seed = multitag_seed(group, cameras, points)
            used_multitag |= seed is not None
        return seed

    seed = initialize(hits)
    if seed is None:
        return None
    fit = fit_corners(hits, cameras, points, seed)
    if fit is None:
        return None
    pose, errors = fit
    if errors.max() > min(1.65, max_error) or np.sqrt(np.mean(errors**2)) > min(1.15, max_error):
        return None
    # Each held-out camera must be predicted by independent synchronized observations.
    # When only two cameras are present, withhold each face and use the other stereo face.
    field = 'camera' if len(views) >= 3 else 'tag_id'
    max_px = max_mm = max_deg = 0.
    for value in sorted({h[field] for h in hits}):
        kept = [h for h in hits if h[field] != value]
        if len({h['camera'] for h in kept}) < 2:
            return None
        init = initialize(kept)
        if init is None:
            return None
        sub = fit_corners(kept, cameras, points, init)
        if sub is None:
            return None
        alternative = sub[0]
        max_mm = max(max_mm, float(np.linalg.norm(pose[:3, 3]-alternative[:3, 3])*1000))
        max_deg = max(max_deg, float(np.rad2deg(Rotation.from_matrix(pose[:3, :3].T @ alternative[:3, :3]).magnitude())))
        for h in hits:
            if h[field] == value:
                pixel = project_pose(cameras[h['camera']], alternative[:3, :3], alternative[:3, 3], points[h['tag_id']])
                max_px = max(max_px, float(np.sqrt(np.mean((pixel-h['corners'])**2))))
        if max_mm > 3. or max_deg > 3. or max_px > min(1.8, max_error):
            return None
    audit = dict(n_views=len(views), source_tag_ids=sorted(tags), source_rms=float(np.sqrt(np.mean(errors**2))),
                 holdout_mm=max_mm, holdout_deg=max_deg, holdout_px=max_px, hits=len(hits))
    if used_multitag:
        audit['multitag_seed_used'] = True
    return pose, audit


def native_seeds(cache, camera, indices, times, recording, family, tags):
    """Read only exact, unambiguous detections at matching camera acquisition times."""
    native = {}
    for tag in tags:
        path = cache / f'tag_{tag}' / f'observations_{camera}.json'
        payload = json.loads(path.read_text())
        config = payload['config']
        if (Path(config['recording']).resolve() != recording.resolve() or config['id'] != tag
                or config['family'] != family):
            raise ValueError(f'Detection cache does not match the recording and tag in {path}')
        choices = payload['candidates']
        seeds = {}
        for frame, index in enumerate(indices):
            if index < 0 or index >= len(choices) or len(choices[index]) != 1:
                continue
            hit = choices[index][0]
            if hit['source'] != 'decoded' or hit['hamming'] != 0 or hit['margin'] < 35:
                continue
            if hit['timestamp_us'] != times[index] or hit['camera'] != camera or hit['tag_id'] != tag:
                raise ValueError(f'Mismatched detection timestamp or identity in {path}')
            seeds[frame] = hit['corners']
        native[tag] = seeds
    return native


def recover_blurred_faces(rows, recording, metadata, cameras, timestamps, cache, points, size, alignment,
                          family, all_ids, max_sync_us, max_error, excluded):
    """Add verified measurements after filtering so existing trajectories keep their original support."""
    stamps = np.array([r['timestamp_us'] for r in rows], dtype=np.int64)
    if not np.array_equal(stamps, timestamps['cam_0'][:len(rows)]):
        raise ValueError('Blur recovery requires matching trajectory and camera timestamps')
    status = np.array([r['status'] for r in rows])
    measured = np.flatnonzero(status == 'measured')
    if not len(measured) or not np.any(status[measured[0]:] == 'lost'):
        return []
    poses = np.full((len(rows), 4, 4), np.nan)
    for i in np.flatnonzero(np.isin(status, ('measured', 'flow_only'))):
        poses[i] = matrix(rows[i]['R'], rows[i]['t'])
    matcher = BlurredFaces(family, sorted(all_ids))
    observations = {}
    for name, stream in STREAMS.items():
        indices = matched_frame_indices(stamps, timestamps[name], max_sync_us)
        native = native_seeds(cache, name, indices, timestamps[name], recording, family, points)
        path = recording / metadata['files']['video_'+stream]
        cap = cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened():
                raise OSError(f'Could not open {path}')
            found = collect_view(cameras[name], cap, indices, stamps, status, poses, points, native, matcher)
        finally:
            cap.release()
        for i, hits in found.items():
            observations.setdefault(i, []).extend(hits)
    offsets = {int(k): np.asarray(v) for k, v in alignment['T_reference_tag'].items()}
    accepted = []
    for i in sorted(observations.keys() - set(excluded)):
        result = verified_pose(observations[i], cameras, points, offsets, alignment['reference_tag_id'], size, max_error)
        if result is None:
            continue
        T, evidence = result
        R, t = T[:3, :3], T[:3, 3]
        rows[i].update(status='flow_only', pose_source='blurred_face_multiview', R=R, t=t,
                       filtered_R=R.copy(), filtered_t=t.copy(), n_valid_tags=len(evidence['source_tag_ids']),
                       n_views=evidence['n_views'], source_tag_ids=evidence['source_tag_ids'],
                       source_rms=evidence['source_rms'])
        accepted.append(dict(frame=i, **evidence))
    return accepted

"""Fit a rigid pose directly to motion-blurred printed faces in synchronized exposures."""
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from ego_blurred_faces import SIZE, SQUARE, smear_pattern, visible_face
from ego_pattern_recovery import NATIVE_ORDER, PatternDecoder
from ego_turn_refit import pose_difference
from track_ego_apriltag import project_pose


PIXELS = np.arange(3, SIZE-2, 2)
U, V = (a.ravel() for a in np.meshgrid(PIXELS, PIXELS))
CORE = (U >= 12) & (U < 48) & (V >= 12) & (V < 48)


def normalize(values):
    return (values - values.mean(axis=-1, keepdims=True)) / np.maximum(5., values.std(axis=-1, keepdims=True))


class ExposurePatterns:
    def __init__(self, family, ids):
        dictionary = PatternDecoder(family, sorted(ids))
        self.labels = dictionary.labels
        bank = []
        displacements = [np.zeros(2)] + [length * np.array([np.cos(angle), np.sin(angle)])
                         for length in (6, 12, 18, 24, 30, 40, 48) for angle in np.arange(12) * np.pi/12]
        for template in dictionary.templates:
            pattern = cv2.resize(template, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
            bank.append([cv2.GaussianBlur(smear_pattern(pattern, delta), (5, 5), .9)[V, U]
                         for delta in displacements])
        self.bank = normalize(np.asarray(bank, dtype=np.float32))
        self.core = normalize(np.asarray(bank, dtype=np.float32)[:, :, CORE])

    def match(self, tag, values):
        label = self.labels.index((tag, 0))
        scores = np.einsum('ij,j->i', self.bank[label], values) / len(values)
        index = int(scores.argmax())
        interior = normalize(values[CORE] * 255.)
        identities = np.einsum("ij,j->i", self.core[:, index], interior) / len(interior)
        alternative = np.max(np.delete(identities, label))
        return self.bank[label, index], scores[index], identities[label], identities[label]-alternative


def crop_faces(image, camera, seed, points):
    xyz = np.concatenate(list(points.values()))
    xy = project_pose(camera, seed[:3,:3], seed[:3,3], xyz)
    low = np.maximum(np.floor(xy.min(0)).astype(int)-80, 0)
    high = np.minimum(np.ceil(xy.max(0)).astype(int)+81, image.shape[::-1])
    if np.any(high-low < 20):
        return None
    return image[low[1]:high[1], low[0]:high[0]].copy(), low


def face_samples(points):
    a, b, d = points[NATIVE_ORDER[[0, 1, 3]]]
    return a + (U[:, None]-SQUARE[0, 0])/48 * (b-a) + (V[:, None]-SQUARE[0, 1])/48 * (d-a)


def read_patch(patch, pose):
    camera, image, origin, xyz = patch
    xy = project_pose(camera, pose[:3,:3], pose[:3,3], xyz) - origin - .5
    return sample_pixels(image, xy)


def sample_pixels(image, xy):
    x, y = np.clip(xy, 0., np.array(image.shape[::-1])-1.001).T
    ix, iy = x.astype(int), y.astype(int)
    dx, dy = x-ix, y-iy
    values = ((1-dy) * ((1-dx)*image[iy, ix] + dx*image[iy, ix+1]) +
              dy * ((1-dx)*image[iy+1, ix] + dx*image[iy+1, ix+1]))
    return normalize(values)


def fit_patches(patches, seed, fixed_position=False):
    def transform(step):
        pose = seed.copy()
        pose[:3,:3] = Rotation.from_rotvec(step[:3]).as_matrix() @ seed[:3,:3]
        if not fixed_position:
            pose[:3,3] += step[3:]
        return pose
    def residual(step):
        pose = transform(step)
        return np.concatenate([read_patch(patch, pose)-model for patch, model in patches.values()])
    fit = least_squares(residual, np.zeros(3 if fixed_position else 6), loss='soft_l1', f_scale=.6,
                        max_nfev=25, ftol=.00012)
    return transform(fit.x)


def match_patches(patches, patterns, pose, strict):
    selected, scores = {}, {}
    for key, patch in patches.items():
        values = read_patch(patch, pose)
        model, score, identity, margin = patterns.match(key[1], values)
        if strict:
            if score < .74 or identity < .56 or margin < .10:
                continue
        elif score < .38:
            continue
        selected[key] = patch, model
        scores[key] = score
    return selected, scores


def enough(patches):
    views = {name for name, _ in patches}
    tags = {tag for _, tag in patches}
    return len(views) >= 3 and sum(sum(key[1] == tag for key in patches) >= 2 for tag in tags) >= 2


def photometric_pose(crops, cameras, points, patterns, seed, original, max_error, *, reference_center=False):
    patches = {}
    for name, (image, low) in crops.items():
        cam = cameras[name]
        for tag, corners in points.items():
            quad = np.float32(project_pose(cam, seed[:3,:3], seed[:3,3], corners)[NATIVE_ORDER] - low - .5)
            if visible_face(quad, image.shape):
                patches[name, tag] = cam, image, low, face_samples(corners)
    if not enough(patches):
        return None
    pose = seed
    for strict in (False, False, True):
        selected, _ = match_patches(patches, patterns, pose, strict)
        if not enough(selected):
            return None
        pose = fit_patches(selected, pose)
    selected, scores = match_patches(patches, patterns, pose, True)
    if not enough(selected):
        return None
    pose = fit_patches(selected, pose)
    free_pose = pose
    if reference_center:
        # A measured reference-tag center fixes translation. Test the observable
        # rotation independently with that same center in every camera/tag holdout.
        pose = free_pose.copy()
        pose[:3,3] = original["filtered"][:3,3]
        pose = fit_patches(selected, pose, fixed_position=True)
        mm, deg = pose_difference(free_pose, pose)
        correction = pose_difference(original["filtered"], pose)[1]
        if mm > 3. or deg > min(5., correction/2):
            return None
    checks = {}
    verified = set(selected)
    for field, name in enumerate(("camera", "tag")):
        worst = np.zeros(3)
        for held in sorted({key[field] for key in selected}):
            support = {key: val for key, val in selected.items() if key[field] != held}
            if len({k[0] for k in support}) < 2:
                return None
            subset = fit_patches(support, pose, fixed_position=reference_center)
            mm, deg = pose_difference(pose, subset)
            if deg > 3. or (not original and mm > 3.):
                return None
            for key, (patch, _) in selected.items():
                if key[field] != held:
                    continue
                _, score, ident, margin = patterns.match(key[1], read_patch(patch, subset))
                cam, _, _, xyz = patch
                xy = [project_pose(cam, p[:3,:3], p[:3,3], xyz) for p in (pose, subset)]
                px = np.sqrt(np.mean(np.sum((xy[0]-xy[1])**2, axis=1)))
                if score < .72 or ident < .54 or margin < .08 or px > min(1.8, max_error):
                    verified.discard(key)
                worst = np.maximum(worst, [mm, deg, px])
        checks[name] = worst.tolist()
    if not enough(verified):
        return None
    # Refit using only the faces identified independently from both holdouts.
    kept = {key: selected[key] for key in sorted(verified)}
    final = fit_patches(kept, pose, fixed_position=reference_center)
    mm, deg = pose_difference(final, pose)
    if mm > 1.5 or deg > 1.:
        return None
    outputs = {}
    for stream in ("raw", "filtered"):
        candidate = final.copy()
        if original:
            old = original[stream]
            if pose_difference(old, final)[1] < 3.:
                return None
            candidate[:3,3] = old[:3,3]
            gains = []
            good = set()
            for key, (patch, _) in kept.items():
                _, before, _, _ = patterns.match(key[1], read_patch(patch, old))
                _, after, identity, margin = patterns.match(key[1], read_patch(patch, candidate))
                if after >= .72 and identity >= .54 and margin >= .08 and after >= before - .035:
                    good.add(key)
                gains.append(after - before)
            if not enough(good) or np.median(gains) < .025:
                return None
        outputs[stream] = candidate
    return outputs, dict(n_views=len({key[0] for key in kept}), source_tag_ids=sorted({key[1] for key in kept}),
                         min_pattern_correlation=float(min(scores[k] for k in kept)), holdouts_mm_deg_px=checks,
                         image_patches=len(kept), fixed_reference_center=bool(reference_center), method="multiview_blur_fit")

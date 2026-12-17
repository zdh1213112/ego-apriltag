"""Timestamp-centred smoothing of an offline camera-frame trajectory on R³ and SO(3)."""

import numpy as np
from scipy.spatial.transform import Rotation


def smooth_offline(rows, cutoff):
    """Fit a local quadratic around each image-supported pose without bridging tracking gaps."""
    for row in rows:
        if row["status"] != "lost":
            row["filtered_t"], row["filtered_R"] = row["t"].copy(), row["R"].copy()
    if cutoff is None or len(rows) < 5:
        return
    if not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("Offline smoothing needs a positive finite cutoff")
    times = np.array([r["time_s"] for r in rows])
    steps = np.diff(times)
    if not np.all(np.isfinite(times)) or np.any(steps <= 0):
        raise ValueError("Offline smoothing needs increasing finite timestamps")
    sigma = np.sqrt(np.log(2.)) / (2 * np.pi * cutoff)
    radius = min(.15, 3 * sigma)
    supported = np.flatnonzero([r["status"] in ("measured", "flow_only") for r in rows])
    breaks = (np.diff(supported) != 1) | (np.diff(times[supported]) > min(.2, 1.5 * np.median(steps)))
    for segment in np.split(supported, np.flatnonzero(breaks) + 1):
        if len(segment) < 5:
            continue
        stamps = times[segment]
        for i in segment:
            low = stamps.searchsorted(times[i] - radius)
            high = stamps.searchsorted(times[i] + radius, side="right")
            near = segment[low:high]
            if rows[i]["status"] == "measured":
                near = np.array([j for j in near if rows[j]["status"] == "measured"], dtype=int)
            if np.count_nonzero(near < i) < 2 or np.count_nonzero(near > i) < 2:
                continue
            x = (times[near] - times[i]) / sigma
            basis = np.stack((np.ones_like(x), x, x * x), axis=1)
            weights = np.exp(-.25 * x * x)
            row = rows[i]
            translations = np.stack([rows[j]["t"] - row["t"] for j in near])
            rotations = Rotation.from_matrix(np.stack([row["R"].T @ rows[j]["R"] for j in near])).as_rotvec()
            # The intercept estimates pose at this timestamp; constant velocity and acceleration
            # survive the fit. A local log chart is unsuitable across a rotation discontinuity.
            if np.max(np.linalg.norm(rotations, axis=1)) > np.pi/2:
                continue
            coef = np.linalg.lstsq(basis * weights[:, None], np.c_[translations, rotations] * weights[:, None],
                                   rcond=None)[0]
            dt, dr = np.split(coef[0], 2)
            if np.linalg.norm(dt) <= .002:
                row["filtered_t"] = row["t"] + dt
            if np.linalg.norm(dr) <= np.deg2rad(2.):
                row["filtered_R"] = row["R"] @ Rotation.from_rotvec(dr).as_matrix()


def refine_multiview_positions(rows, excluded):
    """Correct isolated weak-view translations only where two local fits agree."""
    audit = {}
    if len(rows) < 7:
        return audit
    stamps = np.array([r["timestamp_us"] for r in rows], dtype=np.int64)
    period = np.median(np.diff(stamps))
    views = np.array([r["n_views"] if i not in excluded and r["status"] in ("measured", "flow_only")
                      else 0 for i, r in enumerate(rows)])
    # Freeze the input so that neighbouring corrections cannot reinforce each other.
    positions = np.array([r["filtered_t"] if v else np.full(3, np.nan) for r, v in zip(rows, views)])

    def fit(i, radius):
        window = slice(i - radius, i + radius + 1)
        times = stamps[window]
        dt = (times - stamps[i]) / np.median(np.diff(times))
        basis = np.stack((np.ones_like(dt), dt, dt * dt), axis=1)
        # Strongly downweight single-camera depth while retaining its image evidence.
        weights = (views[window] / 4.) ** 2 * np.exp(-.5 * (dt / (.75 * radius)) ** 2)
        offsets = positions[window] - positions[i]
        coef = np.linalg.lstsq(basis * weights[:, None], offsets * weights[:, None], rcond=None)[0]
        errors = np.linalg.norm(offsets - basis @ coef, axis=1)
        return coef[0], errors[views[window] >= 3].max()

    for i in range(3, len(rows) - 3):
        if views[i] not in (1, 2):
            continue
        window = slice(i - 3, i + 4)
        support = views[window]
        before, after = support[1:3].max(), support[4:6].max()
        if (support.min() < 1 or min(before, after) < 2 or max(before, after) < 3
                or not np.isfinite(positions[window]).all()):
            continue
        steps = np.diff(stamps[window])
        if steps.min() < .5 * period or steps.min() <= 0 or steps.max() > 1.5 * period or steps.sum() > 250000:
            continue
        shift, residual = fit(i, 2)
        distance = np.linalg.norm(shift)
        if not .003 <= distance <= .060 or residual > .005:
            continue
        if min(before, after) == 2:
            # A stereo-only flank needs redundant support and a predominantly radial jump.
            if np.count_nonzero(support >= 3) < 3 or np.count_nonzero(support >= 2) < 5:
                continue
            depth = np.linalg.norm(positions[i])
            if depth < 1.e-6 or abs(shift @ positions[i]) < .95 * distance * depth:
                continue
        wider, residual = fit(i, 3)
        disagreement = np.linalg.norm(shift - wider)
        if disagreement > .002 or residual > .005:
            continue
        rows[i]["filtered_t"] = positions[i] + shift
        audit[i] = dict(shift_mm=float(distance * 1000), disagreement_mm=float(disagreement * 1000))
    return audit


def refine_depth_and_rotation(rows, excluded):
    """Suppress small line-of-sight and orientation jitter within continuous visual tracks."""
    if len(rows) < 7:
        return 0
    times = np.array([row["timestamp_us"] for row in rows], dtype=np.int64)
    period = np.median(np.diff(times))
    views = np.array([row["n_views"] if i not in excluded and row["status"] in ("measured", "flow_only")
                      else 0 for i, row in enumerate(rows)])
    valid = views > 0
    xyz = np.zeros((len(rows), 3))
    rotations = np.zeros((len(rows), 3, 3))
    for i in np.flatnonzero(valid):
        xyz[i], rotations[i] = rows[i]["filtered_t"], rows[i]["filtered_R"]
    valid &= np.isfinite(xyz).all(1) & np.isfinite(rotations).all((1, 2)) & (np.linalg.norm(xyz, axis=1) > 1.e-6)
    windows = np.arange(3, len(rows)-3)[:, None] + np.arange(-3, 4)
    steps = np.diff(times[windows], axis=1)
    good = valid[windows].all(1) & (steps.min(1) > 0) & (steps.min(1) >= .5*period)
    good &= (steps.max(1) <= 1.5*period) & (steps.sum(1) <= 250000)
    good &= (views[windows[:, :3]].max(1) >= 2) & (views[windows[:, 4:]].max(1) >= 2)
    windows = windows[good]
    if not len(windows):
        return 0
    ids = windows[:, 3]
    times_local = (times[windows] - times[ids, None]) / period
    relative = rotations[ids, None].transpose(0, 1, 3, 2) @ rotations[windows]
    angles = Rotation.from_matrix(relative.reshape(-1, 3, 3)).as_rotvec().reshape(len(ids), 7, 3)
    rays = xyz[ids] / np.linalg.norm(xyz[ids], axis=1)[:, None]
    depth = np.sum((xyz[windows] - xyz[ids, None]) * rays[:, None], axis=2)
    values = np.concatenate((depth[:, :, None], angles), axis=2)

    def intercept(radius):
        sl = slice(3-radius, 4+radius)
        t = times_local[:, sl]
        basis = np.stack([np.ones_like(t), t, t*t], axis=2)
        weights = views[windows[:, sl]] * np.exp(-.5*(t / (.75*radius))**2)
        return (np.linalg.pinv(basis * weights[:, :, None])[:, 0:1] @ (values[:, sl] * weights[:, :, None]))[:, 0]

    short, long = intercept(2), intercept(3)
    dz = np.clip((short[:, 0] + long[:, 0]) / 2, -.001, .001)
    # Leave sub-resolution changes alone and reject inconsistent motion estimates.
    dz[(short[:, 0]*long[:, 0] <= 0) | (np.abs(dz) < .0005)
       | (np.abs(short[:, 0] - long[:, 0]) > .0005)] = 0
    dr = short[:, 1:]
    dr[(np.sum(dr * long[:, 1:], axis=1) <= 0) | (np.linalg.norm(dr, axis=1) < np.deg2rad(.25))] = 0
    dr[np.linalg.norm(angles, axis=2).max(1) > np.pi/2] = 0
    dr *= np.minimum(1, np.deg2rad(.5)/np.maximum(np.linalg.norm(dr, axis=1), 1.e-12))[:, None]
    updated = rotations[ids] @ Rotation.from_rotvec(dr).as_matrix()
    for j, i in enumerate(ids):
        if dz[j]:
            rows[i]["filtered_t"] = xyz[i] + dz[j]*rays[j]
        if dr[j].any():
            rows[i]["filtered_R"] = updated[j]
    return int(np.count_nonzero((dz != 0) | dr.any(1)))

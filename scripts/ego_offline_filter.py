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

#!/usr/bin/env python3
"""Measure the effective image time in an EGOViewer recording with stereo background features and the head IMU."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import minimize_scalar
from scipy.spatial.transform import Rotation

from ego_mcap import mcap_reader, recording_parts
from track_ego_apriltag import load_recording, matched_frame_indices


def track_points(before, after, points, initial):
    options = dict(winSize=(17, 17), maxLevel=3, criteria=(3, 22, .025), flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    dest, forward, _ = cv2.calcOpticalFlowPyrLK(before, after, points, initial.copy(), **options)
    if dest is None:
        return None, None
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(after, before, dest, points.copy(), **options)
    if back is None:
        return None, None
    valid = forward[:, 0].astype(bool) & reverse[:, 0].astype(bool)
    valid &= np.linalg.norm((back-points)[:, 0], axis=1) < .5
    return dest, valid


def background_rotation(left, right, next_left, cameras):
    h, w = left.shape
    mask = np.zeros_like(left)
    mask[round(.15*h):round(205*h/300), round(90*w/480):round(390*w/480)] = 255
    points = cv2.goodFeaturesToTrack(left, 240, .005, 5, mask=mask)
    if points is None or len(points) < 20:
        return None
    guess = points.copy()
    guess[:, :, 0] -= 4
    stereo, good = track_points(left, right, points, guess)
    later, tracked = track_points(left, next_left, points, points)
    if good is None or tracked is None or np.count_nonzero(good & tracked) < 18:
        return None
    cam, other = cameras["cam_0"], cameras["cam_1"]
    scale = np.array([cam.width / w, cam.height / h])
    p, q, end = [(v[good & tracked, 0] + .5)*scale - .5 for v in (points, stereo, later)]
    rays = [c.unproject(x) for c, x in ((cam,p),(other,q),(cam,end))]
    normalized = [r[:, :2]/r[:, 2:] for r in rays]
    X = cv2.triangulatePoints(np.column_stack((np.eye(3), np.zeros(3))), np.column_stack((other.R, other.t)),
                              normalized[0].T, normalized[1].T).T
    with np.errstate(invalid="ignore", divide="ignore"):
        X = X[:, :3]/X[:, 3:]
    good = np.isfinite(X).all(axis=1) & (X[:, 2] > .75) & (X[:, 2] < 12) & (rays[2][:, 2] > .35)
    if good.sum() < 16:
        return None
    X, q, image = X[good], q[good], normalized[2][good]
    good = np.linalg.norm(other.project(X @ other.R.T + other.t) - q, axis=1) < 1.2
    X, image = X[good], image[good]
    if len(X) < 16:
        return None
    ok, rot, trans, inliers = cv2.solvePnPRansac(X, image, np.eye(3), None, iterationsCount=120,
            reprojectionError=.005, confidence=.995, flags=cv2.SOLVEPNP_EPNP)
    if not ok or inliers is None or len(inliers) < 16:
        return None
    idx = inliers.ravel()
    rot, trans = cv2.solvePnPRefineLM(X[idx], image[idx], np.eye(3), None, rot, trans)
    if np.linalg.norm(trans) > .10:
        return None
    return -rot.ravel(), len(idx)


def head_gyro(parts):
    stamps, values = [], []
    for part in parts:
        with part.open("rb") as stream:
            for _, _, message, decoded in mcap_reader(stream).iter_decoded_messages(topics=["/imu"]):
                vector = getattr(decoded, "angular_velocity", None)
                if vector is None:
                    continue
                header = getattr(getattr(decoded, "header", None), "timestamp", None)
                stamp = header.ToNanoseconds() if hasattr(header, "ToNanoseconds") else (
                    int(header) if header else message.log_time)
                stamps.append(stamp)
                values.append([vector.x, vector.y, vector.z])
    if len(stamps) < 20:
        raise ValueError("Insufficient timestamped gyro samples on /imu")
    stamps, values = np.asarray(stamps, dtype=np.int64), np.asarray(values, dtype=float)
    order = np.argsort(stamps, kind="stable")
    stamps, values = stamps[order], values[order]
    keep = np.r_[True, np.diff(stamps) > 0] & np.isfinite(values).all(axis=1)
    return stamps[keep], values[keep]


def clock_fit(t, gyro_times, gyro, observations):
    if len(observations) == 0:
        raise ValueError("No background odometry")
    obs = np.array(observations)
    a, b = t[obs[:, 0].astype(int)], t[obs[:, 1].astype(int)]
    integral = cumulative_trapezoid(gyro, gyro_times, axis=0, initial=0)
    velocity = obs[:, 2:5]/(b-a)[:, None]
    def fit(window):
        use = window & (a > gyro_times[0]+.12) & (b < gyro_times[-1]-.12) & (obs[:, 5] >= 20)
        start, end, visual = a[use], b[use], velocity[use]
        if len(start) < 80:
            raise ValueError("Too few background rotations for an independent clock fit")
        visual = visual - np.median(visual, axis=0)
        if np.std(np.linalg.norm(visual, axis=1)) < .02:
            raise ValueError("Insufficient variation in head rotation to identify exposure time")
        def score(shift):
            imu = np.column_stack([(np.interp(end+shift, gyro_times, axis)-np.interp(start+shift, gyro_times, axis))
                                   /(end-start) for axis in integral.T])
            imu -= np.median(imu, axis=0)
            weights = np.ones(len(imu))
            for _ in range(3):
                basis = Rotation.align_vectors(visual, imu, weights=weights)[0]
                residual = np.linalg.norm(visual-basis.apply(imu), axis=1)
                weights = 1/np.maximum(.035, residual)
            return np.mean(np.sqrt(.035**2+residual**2))
        grid = np.arange(-.1, .101, .01)
        costs = np.array([score(k) for k in grid])
        best = int(costs.argmin())
        if best == 0 or best == len(grid)-1:
            raise ValueError("Clock minimum lies outside the search interval")
        result = minimize_scalar(score, bounds=(grid[best]-.01, grid[best]+.01), method="bounded")
        return dict(gyro_offset_ms=1000*result.x, samples=len(start), cost=result.fun)
    fits = {name:fit(w) for name,w in (("full",np.ones(len(a),bool)),("first",a<t[-1]/2),("second",a>=t[-1]/2))}
    if abs(fits["first"]["gyro_offset_ms"] - fits["second"]["gyro_offset_ms"]) > 3:
        raise ValueError("The two halves disagree on exposure timing by more than 3 ms")
    return fits


def estimate(recording):
    metadata, cameras, times = load_recording(recording)
    ts = times["cam_0"]
    pairs = matched_frame_indices(ts, times["cam_1"], 1000)
    caps = [cv2.VideoCapture(str(recording/metadata["files"]["video_"+side])) for side in ("left", "right")]
    observations, previous = [], None
    try:
        # Iterate forward in both video streams. Decode only the sampled stereo pairs.
        last_right = -1
        for i, j in enumerate(pairs):
            if not caps[0].grab():
                raise OSError(f"Left video ended at frame {i}")
            if i % 2 or j < 0 or j <= last_right:
                continue
            for _ in range(last_right+1, j+1):
                if not caps[1].grab():
                    raise OSError(f"Right video ended before frame {j}")
            last_right = j
            images = []
            for cap in caps:
                ok, frame = cap.retrieve()
                if not ok:
                    raise OSError("Could not decode a synchronized stereo pair")
                images.append(cv2.cvtColor(cv2.resize(frame, (480,300), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY))
            if previous is not None and previous[0] == i-2 and ts[i]-ts[i-2] < 100000:
                result = background_rotation(previous[1], previous[2], images[0], cameras)
                if result is not None:
                    observations.append((i-2,i,*result[0],result[1]))
            previous = (i,*images)
    finally:
        for cap in caps:
            cap.release()
    imu_file = recording/metadata["files"]["calibration_imu"]
    content = imu_file.read_text().replace("%YAML:1.0", "")
    nominal_ms = yaml.safe_load(content)["cam0"]["timeshift_cam_imu"]*1000
    gyro_ns, gyro = head_gyro(recording_parts(recording, metadata["files"]["recording"]))
    fits = clock_fit((ts-ts[0])*1.e-6, (gyro_ns-ts[0]*1000)*1.e-9, gyro, observations)
    return dict(recording=str(recording), frames=len(ts), device=metadata["device"].get("serial_number"),
                nominal_cam_to_imu_ms=nominal_ms, estimates=fits,
                exposure_offset_ms=fits["full"]["gyro_offset_ms"]-nominal_ms)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, help="EGOViewer directory with stereo video, camera–IMU calibration and /imu MCAP")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    result = estimate(args.recording.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(f"Effective exposure relative to nominal timestamp: {result['exposure_offset_ms']:+.3f} ms")

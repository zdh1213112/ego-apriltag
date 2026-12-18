#!/usr/bin/env python3
"""Offline, calibrated four-camera multi-tag tracking for EGOViewer recordings.

Output transform convention: p_cam0 = R_cam0_tag @ p_tag + t_cam0_tag.
The KB model is inverted without OpenCV's peripheral theta clipping.
"""

import argparse
import csv
from dataclasses import dataclass, replace
import itertools
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import yaml
from ego_trails import ReferenceTrail
from ego_detector import create_detector, detection_cache_settings
from ego_grippers import add_gripper_options, add_tagsize_options, parse_gripper_groups, parse_tagsizes


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "build"))

STREAMS = {
    "cam_0": "left", "cam_1": "right",
    "cam_2": "right_side", "cam_3": "left_side",
}


@dataclass
class Camera:
    id: str
    K: np.ndarray
    D: np.ndarray
    R: np.ndarray  # cam_0 -> this camera
    t: np.ndarray  # cam_0 -> this camera, meters
    width: int = 1920
    height: int = 1200

    @property
    def center(self):
        return -self.R.T @ self.t

    def project(self, points):
        """KB projection, supporting rays near/beyond 90 degrees."""
        points = np.asarray(points, dtype=float)
        rho = np.linalg.norm(points[..., :2], axis=-1)
        theta = np.arctan2(rho, points[..., 2])
        theta_d = theta.copy()
        for index, coefficient in enumerate(self.D):
            theta_d += coefficient * theta ** (2 * index + 3)
        scale = np.divide(theta_d, rho, out=np.zeros_like(rho), where=rho > 1e-12)
        normalized = points[..., :2] * scale[..., None]
        return normalized * [self.K[0, 0], self.K[1, 1]] + self.K[:2, 2]

    def unproject(self, pixels):
        xy = (np.asarray(pixels, dtype=float) - self.K[:2, 2]) / [self.K[0, 0], self.K[1, 1]]
        radius = np.linalg.norm(xy, axis=-1)
        theta = radius.copy()
        for _ in range(25):
            value, derivative = theta.copy(), np.ones_like(theta)
            for index, coefficient in enumerate(self.D):
                power = 2 * index + 3
                value += coefficient * theta ** power
                derivative += power * coefficient * theta ** (power - 1)
            update = (value - radius) / derivative
            theta = np.clip(theta - update, 0, np.pi - 1e-5)
            if np.max(np.abs(update)) < 1e-12:
                break
        scale = np.divide(np.sin(theta), radius, out=np.ones_like(radius), where=radius > 1e-12)
        return np.concatenate((xy * scale[..., None], np.cos(theta)[..., None]), axis=-1)


def load_recording(directory):
    directory = Path(directory)
    if directory.is_file() and directory.suffix.lower() == ".mcap":
        from ego_mcap import inspect_standalone_mcap, read_mcap_cameras

        calibration, metadata, topics = inspect_standalone_mcap(directory, STREAMS)
        cameras = load_cameras(calibration)
        metadata, timestamps = read_mcap_cameras([directory], metadata, STREAMS, topics)
        return metadata, cameras, timestamps
    if not directory.is_dir():
        raise ValueError(f"Recording path does not exist or is not a directory or supported MCAP: {directory}")
    metadata_paths = sorted(directory.glob("meta_*.json"))
    if not metadata_paths:
        raise ValueError(f"No meta_*.json found in {directory}. "
                         "Pass the original EGOViewer recording directory (usually under recordings/); "
                         "--output specifies where to save tracking results.")
    if len(metadata_paths) > 1:
        raise ValueError(f"Multiple meta_*.json files found in {directory}; pass one recording directory")
    metadata = json.loads(metadata_paths[0].read_text())
    calibration_path = directory / metadata["files"]["calibration_camera"]
    cameras = load_cameras(yaml.safe_load(calibration_path.read_text()))
    if metadata.get("device", {}).get("name") == "EGO-4B":
        streams = metadata.get("streams", {})
        for camera_id, stream in STREAMS.items():
            camera = cameras[camera_id]
            profile = streams.get(f"color_{stream}", {})
            video_size = (profile.get("width"), profile.get("height"))
            # The EGO-4B 1600x1200 profile removes 160 columns from each side of the factory image.
            if (camera.width, camera.height) == (1920, 1200) and video_size == (1600, 1200):
                intrinsics = camera.K.copy()
                intrinsics[0, 2] -= (camera.width - video_size[0]) / 2
                cameras[camera_id] = replace(camera, K=intrinsics, width=video_size[0])
    files = metadata["files"]
    missing_pts = [f"video_{stream}_pts" for stream in STREAMS.values() if f"video_{stream}_pts" not in files]
    if missing_pts:
        if Path(files.get("recording", "")).suffix.lower() != ".mcap":
            raise ValueError(f"Recording metadata lacks timestamp files ({', '.join(missing_pts)}) "
                             "and declares no MCAP recording")
        from ego_mcap import read_mcap_recording
        metadata, timestamps = read_mcap_recording(directory, metadata, STREAMS)
        return metadata, cameras, timestamps
    # EGOViewer PTS CSVs may include optional gap/sequence columns (including blanks).
    # Only the first column, timestamp_us, is needed for frame association.
    timestamps = {
        camera_id: np.loadtxt(directory / files[f"video_{stream}_pts"],
                              delimiter=",", usecols=0, dtype=np.int64, skiprows=1, ndmin=1)
        for camera_id, stream in STREAMS.items()
    }
    return metadata, cameras, timestamps


def load_cameras(calibration):
    cameras = {}
    for row in calibration["cameras"]:
        if row["distortion_model"] != "KB":
            raise ValueError("This tracker requires the recording's KB fisheye calibration")
        intrinsic = row["intrinsics"]
        K = np.array([[intrinsic["fx"], 0, intrinsic["cx"]],
                      [0, intrinsic["fy"], intrinsic["cy"]], [0, 0, 1.]])
        camera = Camera(
            row["id"], K, np.array([row["distortion"][f"k{i}"] for i in range(1, 5)]),
            np.array(row["extrinsics"]["rotation"], dtype=float),
            np.array(row["extrinsics"]["translation"], dtype=float) * 1e-3,
            row["image_width"], row["image_height"],
        )
        if not np.allclose(camera.R.T @ camera.R, np.eye(3), atol=1e-5):
            raise ValueError(f"Invalid camera rotation: {camera.id}")
        cameras[camera.id] = camera
    missing = STREAMS.keys() - cameras.keys()
    if missing:
        raise ValueError(f"Calibration lacks required cameras: {', '.join(sorted(missing))}")
    if not np.allclose(cameras["cam_0"].R, np.eye(3)) or np.linalg.norm(cameras["cam_0"].t) > 1e-6:
        raise ValueError("cam_0 must be the reference camera")
    return cameras


def object_points(size):
    # The binding's corner order is left-bottom, right-bottom, right-top, left-top.
    return np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]], dtype=float) * size / 2


def look_at(direction):
    z = np.asarray(direction) / np.linalg.norm(direction)
    up = np.array([0., 1., 0.])
    if abs(np.dot(up, z)) > 0.95:
        up = np.array([1., 0., 0.])
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.array([x, y, z])


def triangulate(observations, cameras):
    rays = [cameras[o["camera"]].unproject(o["corners"]) @ cameras[o["camera"]].R
            for o in observations]
    origins = [cameras[o["camera"]].center for o in observations]
    points = []
    for corner in range(4):
        normals = [np.eye(3) - np.outer(ray[corner], ray[corner]) for ray in rays]
        A = np.sum(normals, axis=0)
        if np.linalg.cond(A) > 1e7:
            raise ValueError("Insufficient triangulation angle")
        point = np.linalg.solve(A, np.sum([N @ origin for N, origin in zip(normals, origins)], axis=0))
        if any(np.dot(point - origin, ray[corner]) <= 0 for ray, origin in zip(rays, origins)):
            raise ValueError("Triangulation is behind an observed ray")
        points.append(point)
    return np.array(points)


def rigid_fit(object_xyz, measured_xyz):
    U, _, Vt = np.linalg.svd((object_xyz - object_xyz.mean(0)).T @ (measured_xyz - measured_xyz.mean(0)))
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    return R, measured_xyz.mean(0) - R @ object_xyz.mean(0)


def monocular_candidates(observation, camera, points):
    rays = camera.unproject(observation["corners"])
    virtual_R = look_at(rays.mean(0))
    virtual = rays @ virtual_R.T
    pixels = np.ascontiguousarray(virtual[:, :2] / virtual[:, 2:])
    result = cv2.solvePnPGeneric(points, pixels, np.eye(3), None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    candidates = []
    if result[0]:
        for rvec, tvec in zip(result[1], result[2]):
            R_cam_tag = virtual_R.T @ cv2.Rodrigues(rvec)[0]
            t_cam_tag = virtual_R.T @ tvec.ravel()
            candidates.append((camera.R.T @ R_cam_tag, camera.R.T @ (t_cam_tag - camera.t)))
    return candidates


def project_pose(camera, R, t, points):
    world = points @ R.T + t
    return camera.project(world @ camera.R.T + camera.t)


def pose_residual(parameters, observations, cameras, points, weighted=True):
    R = Rotation.from_rotvec(parameters[:3]).as_matrix()
    residuals = []
    for observation in observations:
        difference = project_pose(cameras[observation["camera"]], R, parameters[3:], points) - observation["corners"]
        weight = 0.45 if observation["source"] == "flow" else 1.
        residuals.extend((difference * (weight if weighted else 1.)).ravel())
    return np.asarray(residuals)


class PoseProjectionProblem:
    """Batched KB residuals and analytic pose derivatives for fixed observations."""
    def __init__(self, observations, cameras, points, weighted=True):
        views = [cameras[row["camera"]] for row in observations]
        self.camera_R = np.array([camera.R for camera in views])
        self.camera_t = np.array([camera.t for camera in views])
        self.focal = np.array([[camera.K[0, 0], camera.K[1, 1]] for camera in views])
        self.center = np.array([camera.K[:2, 2] for camera in views])
        self.distortion = np.array([camera.D for camera in views])
        self.points = np.array([points[row["tag_id"]] if isinstance(points, dict) else points
                                for row in observations])
        self.corners = np.array([row["corners"] for row in observations])
        self.weights = np.array([.45 if weighted and row["source"] == "flow" else 1.
                                 for row in observations])[:, None, None]
        self.parameters = None

    def evaluate(self, parameters):
        if self.parameters is not None and np.array_equal(self.parameters, parameters):
            return
        self.parameters = np.array(parameters, copy=True)
        R, self.rotation_derivative = cv2.Rodrigues(parameters[:3])
        world = self.points @ R.T + parameters[3:]
        xyz = np.einsum("vki,vji->vkj", world, self.camera_R) + self.camera_t[:, None, :]
        x, y, z = np.moveaxis(xyz, -1, 0)
        rho2 = x * x + y * y
        rho = np.sqrt(rho2)
        theta = np.arctan2(rho, z)
        theta_d, derivative = theta.copy(), np.ones_like(theta)
        for index in range(self.distortion.shape[1]):
            power = 2 * index + 3
            coefficient = self.distortion[:, index, None]
            theta_d += coefficient * theta ** power
            derivative += power * coefficient * theta ** (power - 1)
        scale = np.divide(theta_d, rho, out=np.zeros_like(rho), where=rho > 1e-12)
        # Use the continuous forward-axis limit for derivatives at rho == 0.
        axial = (rho <= 1e-12) & (z > 1e-12)
        np.divide(1., z, out=scale, where=axial)
        self.predicted = xyz[..., :2] * scale[..., None] * self.focal[:, None, :] + self.center[:, None, :]
        self.geometry = x, y, z, rho2, np.maximum(rho2 + z * z, 1e-24), scale, derivative

    def residual(self, parameters, weighted=True):
        self.evaluate(parameters)
        difference = self.predicted - self.corners
        return (difference * self.weights if weighted else difference).ravel()

    def jacobian(self, parameters):
        self.evaluate(parameters)
        x, y, z, rho2, norm2, scale, derivative = self.geometry
        common = np.divide(derivative * z / norm2 - scale, rho2,
                           out=np.zeros_like(rho2), where=rho2 > 1e-20)
        dz = -derivative / norm2
        projection = np.stack((
            np.stack((scale + common * x * x, common * x * y, dz * x), axis=-1),
            np.stack((common * x * y, scale + common * y * y, dz * y), axis=-1),
        ), axis=-2) * self.focal[:, None, :, None]
        dR = self.rotation_derivative.reshape(3, 3, 3)
        d_world = np.einsum("pij,vkj->vkip", dR, self.points)
        d_camera = np.einsum("vij,vkjp->vkip", self.camera_R, d_world)
        d_translation = np.broadcast_to(self.camera_R[:, None], d_camera.shape)
        pose_derivative = np.concatenate((d_camera, d_translation), axis=-1)
        jac = np.einsum("vkai,vkip->vkap", projection, pose_derivative)
        return (jac * self.weights[..., None]).reshape(-1, 6)


def fit_pose(observations, cameras, size, previous=None, max_error=2.5):
    if not observations:
        return None
    if len({o["tag_id"] for o in observations if "tag_id" in o}) > 1:
        raise ValueError("A pose fit must contain observations of only one tag ID")
    points = object_points(size)
    problem = PoseProjectionProblem(observations, cameras, points)
    candidates = []
    edge_sizes = []
    for pair in itertools.combinations(observations, 2):
        try:
            X = triangulate(pair, cameras)
            edges = np.linalg.norm(np.roll(X, -1, axis=0) - X, axis=1)
            if np.all((edges > size * 0.55) & (edges < size * 1.7)):
                candidates.append(rigid_fit(points, X))
                edge_sizes.extend(edges.tolist())
        except (ValueError, np.linalg.LinAlgError):
            pass
    for observation in observations:
        candidates.extend(monocular_candidates(observation, cameras[observation["camera"]], points))
    if previous is not None:
        candidates.append(previous)
    scored = []
    for R, t in candidates:
        if not np.all(np.isfinite(t)) or not 0.03 < np.linalg.norm(t) < 20:
            continue
        parameters = np.r_[Rotation.from_matrix(R).as_rotvec(), t]
        residual = problem.residual(parameters, weighted=False).reshape(-1, 4, 2)
        camera_errors = np.sqrt(np.mean(residual ** 2, axis=(1, 2)))
        # Median over views prevents a single mis-tracked camera dominating initialization.
        score = np.median(camera_errors) + 0.1 * np.mean(np.minimum(camera_errors, 20))
        if previous is not None and len(observations) == 1:
            # A small planar marker has two near-equivalent monocular orientations.
            score += 0.3 * Rotation.from_matrix(previous[0].T @ R).magnitude()
        scored.append((score, parameters))
    if not scored:
        return None
    parameters = min(scored, key=lambda row: row[0])[1]
    kept = list(observations)
    for _ in range(len(observations) + 1):
        result = least_squares(
            problem.residual, parameters, jac=problem.jacobian, loss="soft_l1",
            f_scale=0.8, max_nfev=60, xtol=1e-7, ftol=1e-7, gtol=1e-7,
            x_scale=np.array([1., 1., 1., 0.2, 0.2, 0.2]),
        )
        parameters = result.x
        residual = problem.residual(parameters, weighted=False).reshape(-1, 4, 2)
        errors = np.sqrt(np.mean(residual ** 2, axis=(1, 2)))
        worst = int(np.argmax(errors))
        if len(kept) > 1 and errors[worst] > max_error:
            kept.pop(worst)
            problem = PoseProjectionProblem(kept, cameras, points)
            continue
        break
    rms = float(np.sqrt(np.mean(problem.residual(parameters, weighted=False) ** 2)))
    if rms > max_error or not np.all(np.isfinite(parameters)):
        return None
    R = Rotation.from_rotvec(parameters[:3]).as_matrix()
    t = parameters[3:]
    center = np.mean(points @ R.T + t, axis=0)
    for observation in kept:
        camera = cameras[observation["camera"]]
        direction = camera.unproject(np.mean(observation["corners"], axis=0)[None])[0]
        if np.dot(camera.R @ center + camera.t, direction) <= 0:
            return None
    return {"R": R, "t": t, "rms": rms, "observations": kept,
            "triangulated_edges_m": edge_sizes}


def fit_rigid_detections(detections, cameras, points, size, alignment, prior=None, max_error=3.,
                         allow_single_view=False, max_hypotheses=6, *, prior_only=False, initial_gate=None):
    """Choose among duplicate IDs using a common multi-tag, multi-camera pose."""
    if not detections:
        return None
    groups = {}
    hypotheses = [] if prior is None else [prior]
    inverses = ({} if prior_only else
                {int(key): np.linalg.inv(value) for key, value in alignment["T_reference_tag"].items()})
    for observation in detections:
        key = (observation["camera"], observation["tag_id"])
        groups.setdefault(key, []).append(observation)
        if prior_only:
            continue
        for R, t in monocular_candidates(observation, cameras[key[0]], object_points(size)):
            if np.isfinite(t).all() and .03 < np.linalg.norm(t) < 20:
                hypotheses.append(matrix(R, t) @ inverses[key[1]])

    def assignments(T, threshold):
        found, errors = [], []
        for (camera_id, tag_id), choices in groups.items():
            predicted = project_pose(cameras[camera_id], T[:3, :3], T[:3, 3], points[tag_id])
            values = [float(np.sqrt(np.mean((predicted - row["corners"]) ** 2))) for row in choices]
            best = int(np.argmin(values))
            decoded_choices = [i for i, row in enumerate(choices)
                               if row["source"] in ("decoded", "rectified") and values[i] <= values[best] + .5]
            if decoded_choices:
                best = min(decoded_choices, key=lambda index: values[index])
            if values[best] <= threshold:
                found.append(choices[best])
                errors.append(values[best])
        if prior is not None:
            distant = (np.linalg.norm(T[:3, 3] - prior[:3, 3]) > .25
                       or Rotation.from_matrix(prior[:3, :3].T @ T[:3, :3]).magnitude() > np.deg2rad(60))
            tracked_cameras = {row["camera"] for row in found if row["source"] in ("backward_flow", "forward_flow")}
            if distant and len(tracked_cameras) < 2:
                return [], []
        return found, errors

    def score(found, errors):
        return (len({row["tag_id"] for row in found}), len(found), -float(np.mean(errors))) if found else (0, 0, -np.inf)

    ranked = []
    for T in hypotheses:
        found, errors = assignments(T, max_error * 2 if initial_gate is None else initial_gate)
        if found:
            ranked.append((score(found, errors), T, found))
    best = None
    for _, T, found in sorted(ranked, key=lambda item: item[0], reverse=True)[:max_hypotheses]:
        parameters = np.r_[Rotation.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]]

        for _ in range(2):
            problem = PoseProjectionProblem(found, cameras, points, weighted=False)
            fitted = least_squares(problem.residual, parameters, jac=problem.jacobian,
                                    loss="soft_l1", f_scale=.8, max_nfev=50)
            parameters = fitted.x
            T = matrix(Rotation.from_rotvec(parameters[:3]).as_matrix(), parameters[3:])
            found, errors = assignments(T, max_error)
            if not found:
                break
        ids = sorted({row["tag_id"] for row in found})
        camera_ids = {row["camera"] for row in found}
        decoded = any(row["source"] in ("decoded", "rectified") for row in found)
        tracked_cameras = {row["camera"] for row in found if row["source"] in ("backward_flow", "forward_flow")}
        if not decoded and len(camera_ids) < 2:
            continue
        # A single ID is usable only with multi-view agreement and a nearby anchor prediction.
        if not found or (len(ids) < 2 and (prior is None or (len(camera_ids) < 2 and not allow_single_view))):
            continue
        if len(ids) == 1 and decoded and len(tracked_cameras) < 2 and (np.linalg.norm(T[:3, 3] - prior[:3, 3]) > .10
                             or Rotation.from_matrix(prior[:3, :3].T @ T[:3, :3]).magnitude() > np.deg2rad(25)):
            continue
        current = score(found, errors)
        if best is None or current > best[0]:
            best = (current, {"R": T[:3, :3], "t": T[:3, 3], "source_tag_ids": ids,
                              "n_views": len(camera_ids), "n_valid_tags": len(ids),
                              "source_rms": float(np.sqrt(np.mean(np.square(errors)))),
                              "status": "measured" if decoded else "flow_only",
                              "observations": found})
    return None if best is None else best[1]


def local_detection(gray, camera, last_corners, detector, tag_id):
    direction = camera.unproject(last_corners).mean(0)
    virtual_R = look_at(direction)
    side, focal = 256, 750.
    yy, xx = np.indices((side, side), dtype=float)
    rays = np.stack(((xx - side / 2) / focal, (yy - side / 2) / focal, np.ones_like(xx)), axis=-1)
    raw_pixels = camera.project(rays @ virtual_R)
    virtual = cv2.remap(gray, raw_pixels[..., 0].astype(np.float32),
                        raw_pixels[..., 1].astype(np.float32), cv2.INTER_LINEAR)
    detect = getattr(detector, "detect_local", detector.detect)
    choices = [d for d in detect(virtual) if d["id"] == tag_id and d["margin"] >= 25]
    if len(choices) != 1:
        return None
    detection = choices[0]
    corners = detection["lb-rb-rt-lt"]
    rays = np.column_stack(((corners[:, 0] - side / 2) / focal,
                            (corners[:, 1] - side / 2) / focal, np.ones(4)))
    corners = camera.project(rays @ virtual_R)
    if np.any(corners < 3) or np.any(corners[:, 0] >= camera.width - 3) or np.any(corners[:, 1] >= camera.height - 3):
        return None
    return {"corners": corners.tolist(), "margin": float(detection["margin"]),
            "hamming": detection["hamming"], "source": "rectified"}


def flow_corners(previous_gray, gray, corners):
    previous = np.array(corners, dtype=np.float32).reshape(-1, 1, 2)
    options = dict(winSize=(21, 21), maxLevel=3,
                   criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    current, status, error = cv2.calcOpticalFlowPyrLK(previous_gray, gray, previous, None, **options)
    if current is None or not status.all() or np.max(error) > 25:
        return None
    returned, back_status, _ = cv2.calcOpticalFlowPyrLK(gray, previous_gray, current, None, **options)
    if returned is None or not back_status.all() or np.max(np.linalg.norm(returned - previous, axis=2)) > 0.8:
        return None
    polygon = current.reshape(4, 2)
    if not cv2.isContourConvex(polygon) or abs(cv2.contourArea(polygon)) < 100:
        return None
    return polygon


@dataclass
class TagTrackingState:
    previous_corners: np.ndarray = None
    rectification_corners: np.ndarray = None
    last_decoded: int = -100


def track_tag(gray, previous_gray, camera, detections, detector, tag_id, state, index, flow_max_frames):
    matches = [d for d in detections if d["id"] == tag_id]
    observation = None
    if len(matches) == 1:
        detection = matches[0]
        observation = {"corners": detection["lb-rb-rt-lt"].tolist(),
                       "margin": float(detection["margin"]),
                       "hamming": detection["hamming"], "source": "decoded"}
    if observation is None and state.rectification_corners is not None and index - state.last_decoded <= 8:
        observation = local_detection(gray, camera, state.rectification_corners, detector, tag_id)
    if observation is not None:
        state.last_decoded = index
    elif previous_gray is not None and state.previous_corners is not None and index - state.last_decoded <= flow_max_frames:
        tracked = flow_corners(previous_gray, gray, state.previous_corners)
        if tracked is not None:
            # Do not let optical flow relabel a different, currently decoded tag.
            overlaps_other = any(
                d["id"] != tag_id and cv2.pointPolygonTest(
                    tracked.astype(np.float32), tuple(np.mean(d["lb-rb-rt-lt"], axis=0)), False) >= 0
                for d in detections
            )
            if not overlaps_other:
                observation = {"corners": tracked.tolist(), "margin": None,
                               "hamming": None, "source": "flow"}
    if observation is not None:
        observation["tag_id"] = tag_id
        state.previous_corners = np.array(observation["corners"])
        state.rectification_corners = state.previous_corners.copy()
    else:
        # KLT coordinates must belong to previous_gray, never an older frame.
        state.previous_corners = None
    return observation


def collect_tag_observations(directory, outputs, metadata, cameras, timestamps, args,
                             candidate_observations=None, *, decoded_only=False):
    """Decode each video frame once, with separate tracking state/cache per ID."""
    device = getattr(args, "device", "cpu")
    detector = None
    summaries = {tag_id: {} for tag_id in outputs}
    if candidate_observations is not None:
        candidate_observations.update({tag_id: {} for tag_id in outputs})
    for camera_id, stream in STREAMS.items():
        pending = {}
        for tag_id, output in outputs.items():
            cache = output / f"observations_{camera_id}.json"
            expected = {"recording": str(directory.resolve()),
                        "family": args.family, "id": tag_id, "frames": args.max_frames,
                        "flow_max_frames": args.flow_max_frames, "tracking_version": 4}
            expected.update(detection_cache_settings(device))
            if decoded_only:
                expected["decoded_only"] = True
            if args.reuse_detections and cache.exists():
                payload = json.loads(cache.read_text())
                if payload.get("config") != expected:
                    raise ValueError(f"Cached detection settings differ: {cache}. "
                                     "Run once without --reuse-detections to rebuild all duplicate candidates.")
                summaries[tag_id][camera_id] = payload["frames"]
                if candidate_observations is not None:
                    candidate_observations[tag_id][camera_id] = payload["candidates"]
                print(f"Reused detections for ID {tag_id} / {camera_id}", flush=True)
            else:
                pending[tag_id] = (cache, expected)
        if not pending:
            continue
        if detector is None:
            detector = create_detector(args.family, device)
            if device == "cuda":
                cpu_work = "shared-tag association" if decoded_only else "local searches"
                print(f"CUDA detector: {detector.gpu_name}; CPU {cpu_work} and KB pose fitting", flush=True)
        path = directory / metadata["files"][f"video_{stream}"]
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            raise RuntimeError(f"Cannot open {path}")
        camera = cameras[camera_id]
        states = {tag_id: TagTrackingState() for tag_id in pending}
        observations = {tag_id: [] for tag_id in pending}
        candidates = {tag_id: [] for tag_id in pending}
        previous_gray = None
        limit = min(len(timestamps[camera_id]), args.max_frames or len(timestamps[camera_id]))
        try:
            for index in range(limit):
                ok, image = capture.read()
                if not ok:
                    raise RuntimeError(f"Early video end: {path}, frame {index}")
                if image.shape[:2] != (camera.height, camera.width):
                    height, width = image.shape[:2]
                    raise ValueError(f"{camera_id}: video resolution {width}x{height} differs from "
                                     f"calibration {camera.width}x{camera.height} ({path})")
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                detections = [d for d in detector.detect(gray) if d["margin"] >= 25]
                for tag_id, state in states.items():
                    observation = (None if decoded_only else
                                   track_tag(gray, previous_gray, camera, detections, detector,
                                             tag_id, state, index, args.flow_max_frames))
                    if observation is not None:
                        observation.update(camera=camera_id, frame=index,
                                           timestamp_us=int(timestamps[camera_id][index]))
                    observations[tag_id].append(observation)
                    choices = [{"corners": d["lb-rb-rt-lt"].tolist(),
                                "tag_id": tag_id, "source": "decoded",
                                "margin": float(d["margin"]), "hamming": d["hamming"],
                                "camera": camera_id, "frame": index,
                                "timestamp_us": int(timestamps[camera_id][index])}
                               for d in detections if d["id"] == tag_id]
                    if observation is not None and observation["source"] != "decoded":
                        choices.append(observation)
                    candidates[tag_id].append(choices)
                previous_gray = gray
                if index % 120 == 0:
                    if decoded_only:
                        counts = ", ".join(f"ID {tag_id}: {sum(map(bool, values))}"
                                           for tag_id, values in candidates.items())
                        phase = "decoded frames (before gripper association)"
                    else:
                        counts = ", ".join(f"ID {tag_id}: {sum(o is not None for o in values)}"
                                           for tag_id, values in observations.items())
                        phase = "seed observations (before rigid filtering)" if len(outputs) > 1 else "observed"
                    print(f"{camera_id} {index + 1}/{limit}: {counts} {phase}", flush=True)
        finally:
            capture.release()
        for tag_id, (cache, expected) in pending.items():
            cache.write_text(json.dumps({"config": expected, "frames": observations[tag_id],
                                         "candidates": candidates[tag_id]}))
            summaries[tag_id][camera_id] = observations[tag_id]
            if candidate_observations is not None:
                candidate_observations[tag_id][camera_id] = candidates[tag_id]
    return summaries


def collect_observations(directory, output, metadata, cameras, timestamps, args):
    return collect_tag_observations(directory, {args.tag_id: output}, metadata,
                                    cameras, timestamps, args)[args.tag_id]


class AdaptiveFilter:
    """Causal position and SO(3) filtering. A None cutoff passes poses through."""
    def __init__(self, cutoff=4., beta=8.):
        self.cutoff, self.beta = cutoff, beta
        self.R = self.t = self.raw_t = self.raw_R = self.timestamp = None
        self.velocity = np.zeros(3)
        self.angular_velocity = np.zeros(3)

    def update(self, R, t, timestamp):
        if self.cutoff is None:
            return R.copy(), t.copy()
        if self.timestamp is None or timestamp - self.timestamp > 0.2:
            self.R, self.t, self.raw_R, self.raw_t = R.copy(), t.copy(), R.copy(), t.copy()
            self.velocity[:] = 0
            self.angular_velocity[:] = 0
        else:
            dt = timestamp - self.timestamp
            speed = (t - self.raw_t) / dt
            angular = Rotation.from_matrix(self.raw_R.T @ R).as_rotvec() / dt
            derivative_alpha = 1 / (1 + 1 / (2 * np.pi * 2 * dt))
            self.velocity += derivative_alpha * (speed - self.velocity)
            self.angular_velocity += derivative_alpha * (angular - self.angular_velocity)
            alpha_t = 1 / (1 + 1 / (2 * np.pi * (self.cutoff + self.beta * np.linalg.norm(self.velocity)) * dt))
            alpha_r = 1 / (1 + 1 / (2 * np.pi * (self.cutoff + 0.8 * np.linalg.norm(self.angular_velocity)) * dt))
            self.t += alpha_t * (t - self.t)
            delta = Rotation.from_matrix(self.R.T @ R).as_rotvec()
            self.R = self.R @ Rotation.from_rotvec(delta * alpha_r).as_matrix()
            self.raw_t, self.raw_R = t.copy(), R.copy()
        self.timestamp = timestamp
        return self.R.copy(), self.t.copy()


def matched_frame_indices(reference_times, camera_times, max_sync_us):
    """Map each reference timestamp to a camera frame index, or -1 if missing."""
    if not len(camera_times):
        return np.full(len(reference_times), -1, dtype=int)
    insertion = np.searchsorted(camera_times, reference_times)
    before = np.clip(insertion - 1, 0, len(camera_times) - 1)
    after = np.clip(insertion, 0, len(camera_times) - 1)
    delta_before = np.abs(camera_times[before] - reference_times)
    delta_after = np.abs(camera_times[after] - reference_times)
    nearest = np.where(delta_before <= delta_after, before, after)
    return np.where(np.minimum(delta_before, delta_after) <= max_sync_us, nearest, -1)


def read_matched_frames(capture, indices, camera_id):
    """Read frames in reference order, preserving holes and avoiding redundant seeks."""
    last, image = None, None
    for frame in indices:
        if frame < 0:
            yield None
            continue
        if frame != last:
            if (last is None or frame != last + 1) and not capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame)):
                raise RuntimeError(f"Cannot seek {camera_id} to frame {frame}")
            ok, image = capture.read()
            if not ok:
                raise RuntimeError(f"Cannot decode {camera_id}/{frame}")
            last = frame
        yield image


def associate_frames(observations, timestamps, max_sync_us, limit):
    reference_times = timestamps["cam_0"][:limit]
    frames = [[] for _ in reference_times]
    for camera_id, camera_times in timestamps.items():
        camera_observations = observations[camera_id]
        for frame, index in zip(frames, matched_frame_indices(reference_times, camera_times, max_sync_us)):
            if 0 <= index < len(camera_observations):
                observation = camera_observations[index]
                if observation is not None:
                    frame.extend(observation if isinstance(observation, list) else [observation])
    return frames


def missing_camera_frame(width, height, camera_id):
    image = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.putText(image, f"{camera_id} | NO SYNCHRONIZED FRAME", (10, 23),
                cv2.FONT_HERSHEY_SIMPLEX, .55, (240, 240, 240), 1, cv2.LINE_AA)
    return image


def solve_sequence(frames, timestamps, cameras, args):
    results = []
    filter_state = AdaptiveFilter(args.cutoff)
    previous = None
    last_valid = -np.inf
    for index, observations in enumerate(frames):
        timestamp = (int(timestamps["cam_0"][index]) - int(timestamps["cam_0"][0])) * 1e-6
        seed = previous if timestamp - last_valid < 0.2 else None
        pose = fit_pose(observations, cameras, args.tagsize, seed, args.max_reprojection)
        result = {"frame": index, "time_s": timestamp,
                  "timestamp_us": int(timestamps["cam_0"][index]), "status": "lost"}
        if pose is not None:
            R, t = pose["R"], pose["t"]
            # Reject physically implausible jumps, rather than dragging the filter across them.
            jump_ok = True
            if previous is not None and timestamp - last_valid < 0.1:
                dt = timestamp - last_valid
                translation_jump = np.linalg.norm(t - previous[1])
                rotation_jump = Rotation.from_matrix(previous[0].T @ R).magnitude()
                jump_ok = translation_jump < 0.025 + 3. * dt and rotation_jump < np.deg2rad(15) + 6 * dt
            if jump_ok:
                kept = pose["observations"]
                decoded = sum(o["source"] != "flow" for o in kept)
                # Undecoded corners require agreement between at least two cameras.
                if decoded or len(kept) >= 2:
                    filtered_R, filtered_t = filter_state.update(R, t, timestamp)
                    result.update(status="measured" if decoded else "flow_only",
                                  R=R, t=t, filtered_R=filtered_R, filtered_t=filtered_t,
                                  rms=pose["rms"], n_views=len(kept), n_decoded=decoded,
                                  cameras=[o["camera"] for o in kept],
                                  edge_sizes=pose["triangulated_edges_m"])
                    previous = (R, t)
                    last_valid = timestamp
        # No fabricated poses during a long dropout; NaNs in the exported arrays.
        results.append(result)
        if index % 120 == 0:
            valid = sum(r["status"] != "lost" for r in results)
            print(f"pose {index + 1}/{len(frames)}: {valid} valid", flush=True)
    return results


def matrix(R, t):
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = R, t
    return transform


def export_results(output, results, cameras, timestamps, observations, args):
    count = len(results)
    raw = np.full((count, 4, 4), np.nan)
    filtered = raw.copy()
    header = ["frame", "timestamp_us", "time_s", "status", "n_views", "n_decoded", "reprojection_rms_px"]
    header += [f"{prefix}_{axis}" for prefix in ("raw_t_m", "filtered_t_m") for axis in "xyz"]
    header += [f"{prefix}_{axis}" for prefix in ("raw_q", "filtered_q") for axis in ("x", "y", "z", "w")]
    header += ["cameras"]
    previous_quaternions = [None, None]
    with (output / "poses.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        for result in results:
            valid = result["status"] != "lost"
            row = [result["frame"], result["timestamp_us"], result["time_s"], result["status"],
                   result.get("n_views", 0), result.get("n_decoded", 0), result.get("rms", np.nan)]
            if valid:
                i = result["frame"]
                raw[i] = matrix(result["R"], result["t"])
                filtered[i] = matrix(result["filtered_R"], result["filtered_t"])
                quaternions = []
                for slot, rotation in enumerate((result["R"], result["filtered_R"])):
                    quaternion = Rotation.from_matrix(rotation).as_quat()
                    if previous_quaternions[slot] is not None and np.dot(quaternion, previous_quaternions[slot]) < 0:
                        quaternion = -quaternion
                    previous_quaternions[slot] = quaternion
                    quaternions.extend(quaternion)
                row += [*result["t"], *result["filtered_t"], *quaternions]
            else:
                row += [np.nan] * 14
            writer.writerow(row + [";".join(result.get("cameras", []))])
    np.savez_compressed(output / "poses.npz", T_cam0_tag_raw=raw,
                        T_cam0_tag_filtered=filtered,
                        timestamp_us=np.array([r["timestamp_us"] for r in results]),
                        status=np.array([r["status"] for r in results]))
    valid = [row for row in results if row["status"] != "lost"]
    edges = [edge for row in valid for edge in row["edge_sizes"]]
    sync = {}
    for camera_id, times in timestamps.items():
        differences = []
        for timestamp in timestamps["cam_0"][:count]:
            index = int(np.searchsorted(times, timestamp))
            differences.append(min(abs(int(times[j]) - int(timestamp))
                                   for j in (index - 1, index) if 0 <= j < len(times)))
        sync[camera_id] = {"median_us": float(np.median(differences)), "max_us": int(max(differences))}
    summary = {
        "recording": str(args.recording.resolve()), "family": args.family, "id": args.tag_id,
        "detector_device": getattr(args, "device", "cpu"),
        "tagsize_m": args.tagsize, "reference_frame": "cam_0 / Color_Left optical frame",
        "transform_convention": "p_cam0 = R_cam0_tag @ p_tag + t_cam0_tag",
        "extrinsics_translation_input_unit": "mm", "output_translation_unit": "m",
        "camera_model": "KB: theta + k1*theta^3 + k2*theta^5 + k3*theta^7 + k4*theta^9",
        "frames": count, "valid_frames": len(valid), "lost_frames": count - len(valid),
        "decoded_pose_frames": sum(r["status"] == "measured" for r in results),
        "flow_only_pose_frames": sum(r["status"] == "flow_only" for r in results),
        "view_count_histogram": {str(n): sum(r.get("n_views", 0) == n for r in results) for n in range(5)},
        "reprojection_rms_px_median": float(np.median([r["rms"] for r in valid])) if valid else None,
        "reprojection_rms_px_p95": float(np.percentile([r["rms"] for r in valid], 95)) if valid else None,
        "triangulated_edge_median_mm": float(np.median(edges) * 1000) if edges else None,
        "timestamp_sync": sync,
        "cameras": {key: {"stream": STREAMS[key], "center_in_cam0_m": camera.center.tolist(),
                           "observations": {source: sum(o is not None and o["source"] == source
                                                        for o in observations[key])
                                            for source in ("decoded", "rectified", "flow")}}
                    for key, camera in cameras.items()},
        "limitations": ["Reprojection error measures internal consistency, not absolute 3D accuracy.",
                        "A four-centimeter tag limits monocular tilt observability.",
                        "IMU is not fused; output is relative to cam_0, not a fixed world frame.",
                        "The causal filter introduces a small motion-dependent delay.",
                        "Long dropouts remain lost/NaN; optical-flow-only frames are explicitly marked."],
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def aggregate_tag_status(status):
    """A group is lost only when every tag failed the individual pose gates."""
    status = np.asarray(status)
    if status.ndim != 2 or status.shape[1] == 0:
        raise ValueError("Tag status must have shape (frames, tags), with at least one tag")
    if not np.all(np.isin(status, ["lost", "flow_only", "measured"])):
        raise ValueError("Unknown tag tracking status")
    overall = np.full(status.shape[0], "lost", dtype="U9")
    overall[np.any(status == "flow_only", axis=1)] = "flow_only"
    overall[np.any(status == "measured", axis=1)] = "measured"
    return overall, np.count_nonzero(status != "lost", axis=1)


def rigid_transform_consensus(rotations, translations, frame_ids=None, min_samples=3,
                              min_fraction=.5, max_translation=.01, max_rotation_deg=10.):
    """Find a fixed transform with bounded errors, counting distinct frames."""
    rotations, translations = np.asarray(rotations), np.asarray(translations)
    if len(rotations) < min_samples:
        return None
    frame_ids = np.arange(len(rotations)) if frame_ids is None else np.asarray(frame_ids)
    required = max(min_samples, int(np.ceil(len(np.unique(frame_ids)) * min_fraction)))
    max_angle = np.deg2rad(max_rotation_deg)
    best, best_score = None, None
    for index in np.unique(np.linspace(0, len(rotations) - 1, min(192, len(rotations)), dtype=int)):
        errors_t = np.linalg.norm(translations - translations[index], axis=1)
        errors_R = (Rotation.from_matrix(rotations[index]).inv()
                    * Rotation.from_matrix(rotations)).magnitude()
        keep = (errors_t <= max_translation) & (errors_R <= max_angle)
        support = len(np.unique(frame_ids[keep]))
        score = (support, -float(np.median(errors_t[keep] / max_translation
                                          + errors_R[keep] / max_angle)))
        if best_score is None or score > best_score:
            best, best_score = keep, score
    if best_score[0] < required:
        return None
    for _ in range(3):
        # One sample per frame prevents duplicate detections from inflating support.
        chosen = np.flatnonzero(best)
        _, unique = np.unique(frame_ids[chosen], return_index=True)
        chosen = chosen[unique]
        center_R = Rotation.from_matrix(rotations[chosen]).mean()
        center_t = np.median(translations[chosen], axis=0)
        errors_t = np.linalg.norm(translations - center_t, axis=1)
        errors_R = (center_R.inv() * Rotation.from_matrix(rotations)).magnitude()
        keep = (errors_t <= max_translation) & (errors_R <= max_angle)
        if len(np.unique(frame_ids[keep])) < required:
            return None
        if np.array_equal(best, keep):
            break
        best = keep
    return {"T": matrix(center_R.as_matrix(), center_t), "inliers": best,
            "support_frames": len(np.unique(frame_ids[best])),
            "translation_p95_mm": float(np.percentile(errors_t[best], 95) * 1000),
            "rotation_p95_deg": float(np.rad2deg(np.percentile(errors_R[best], 95)))}


def estimate_tag_alignment(tag_results, reference_id=None, min_samples=3, allow_partial=False,
                           max_translation=.01, max_rotation_deg=10.):
    """Calibrate only tag pairs with a consistent fixed relative transform."""
    tag_ids = list(tag_results)
    reference_id = tag_ids[0] if reference_id is None else reference_id
    if reference_id not in tag_results:
        raise ValueError("The global reference ID must be one of the tracked IDs")
    active = {tag_id for tag_id, rows in tag_results.items()
              if any(row["status"] != "lost" for row in rows)}
    edges = []
    for first, second in itertools.combinations(tag_ids, 2):
        pairs = [(a, b) for a, b in zip(tag_results[first], tag_results[second])
                 if a["status"] == b["status"] == "measured"]
        multiview = [(a, b) for a, b in pairs if min(a["n_views"], b["n_views"]) >= 2]
        if len(multiview) >= min_samples:
            pairs = multiview
        if len(pairs) < min_samples:
            continue
        rotations = [a["R"].T @ b["R"] for a, b in pairs]
        translations = [a["R"].T @ (b["t"] - a["t"]) for a, b in pairs]
        consensus = rigid_transform_consensus(rotations, translations, min_samples=min_samples,
                                             max_translation=max_translation,
                                             max_rotation_deg=max_rotation_deg)
        edge = {"from_id": first, "to_id": second, "samples": len(pairs),
                "accepted": consensus is not None}
        if consensus is None:
            edge.update(inliers=0, rejection_reason="No majority with a stable relative transform")
        else:
            edge.update(T_from_to=consensus["T"].tolist(), inliers=consensus["support_frames"],
                        translation_p95_mm=consensus["translation_p95_mm"],
                        rotation_p95_deg=consensus["rotation_p95_deg"])
        edges.append(edge)
    transforms = {reference_id: np.eye(4)}
    paths = {reference_id: [reference_id]}
    while active - transforms.keys():
        choices = [edge for edge in edges if edge["accepted"]
                   and (edge["from_id"] in transforms) != (edge["to_id"] in transforms)]
        if not choices:
            if allow_partial:
                break
            missing = sorted(active - transforms.keys())
            raise ValueError(f"Cannot align tag IDs {missing} to ID {reference_id}: "
                             f"need at least {min_samples} consistent simultaneous measured poses connecting the IDs")
        edge = max(choices, key=lambda item: item["inliers"] / (
            1 + (item["translation_p95_mm"] / 2) ** 2 + (item["rotation_p95_deg"] / 2) ** 2))
        first, second = edge["from_id"], edge["to_id"]
        transform = np.array(edge["T_from_to"])
        if first not in transforms:
            first, second, transform = second, first, np.linalg.inv(transform)
        transforms[second] = transforms[first] @ transform
        paths[second] = paths[first] + [second]
    return {"reference_tag_id": reference_id,
            "assumption": "Tags remain fixed relative to one another; estimated from this recording, not a surveyed rig calibration.",
            "transform_convention": "p_reference = T_reference_tag @ p_tag",
            "T_reference_tag": {str(tag_id): transform.tolist() for tag_id, transform in transforms.items()},
            "paths": {str(tag_id): path for tag_id, path in paths.items()},
            "unobserved_tag_ids": sorted(set(tag_ids) - active),
            "unaligned_tag_ids": sorted(active - transforms.keys()),
            "quality_limits": {"translation_m": max_translation, "rotation_deg": max_rotation_deg,
                               "minimum_inlier_fraction": .5}, "edges": edges}


def fuse_tag_results(tag_results, reference_id=None, cutoff=4., alignment=None):
    """Fuse available tag poses after converting each to the same tag frame."""
    tag_ids = list(tag_results)
    first_rows = tag_results[tag_ids[0]]
    for rows in tag_results.values():
        if [row["timestamp_us"] for row in rows] != [row["timestamp_us"] for row in first_rows]:
            raise ValueError("Tag pose timestamps must match for global fusion")
    alignment = estimate_tag_alignment(tag_results, reference_id) if alignment is None else alignment
    inverses = {int(tag_id): np.linalg.inv(transform)
                for tag_id, transform in alignment["T_reference_tag"].items()}
    tag_ids = [tag_id for tag_id in tag_ids if tag_id in inverses]
    status = np.array([[row["status"] for row in tag_results[tag_id]] for tag_id in tag_ids]).T
    overall, n_valid = aggregate_tag_status(status)
    filter_state = AdaptiveFilter(cutoff)
    results = []
    for index, first in enumerate(first_rows):
        result = {key: first[key] for key in ("frame", "timestamp_us", "time_s")}
        result.update(status=str(overall[index]), n_valid_tags=int(n_valid[index]), source_tag_ids=[])
        if result["status"] != "lost":
            # Prefer current decoded poses; flow-only poses provide the fallback.
            source_ids = [tag_id for tag_id in tag_ids
                          if tag_results[tag_id][index]["status"] == result["status"]]
            sources = [tag_results[tag_id][index] for tag_id in source_ids]
            transforms = [matrix(row["R"], row["t"]) @ inverses[tag_id]
                          for tag_id, row in zip(source_ids, sources)]
            rotations = np.array([transform[:3, :3] for transform in transforms])
            positions = np.array([transform[:3, 3] for transform in transforms])
            weights = np.array([row["n_views"] / max(row["rms"], .5) ** 2 for row in sources])
            distances = np.linalg.norm(positions[:, None] - positions[None, :], axis=2)
            angles = np.array([(Rotation.from_matrix(R).inv() * Rotation.from_matrix(rotations)).magnitude()
                               for R in rotations])
            center = int(np.argmin((distances / .02 + angles / np.deg2rad(15)) @ weights))
            keep = (distances[center] <= .02) & (angles[center] <= np.deg2rad(15))
            R = Rotation.from_matrix(rotations[keep]).mean(weights=weights[keep]).as_matrix()
            t = np.average(positions[keep], axis=0, weights=weights[keep])
            filtered_R, filtered_t = filter_state.update(R, t, first["time_s"])
            kept = [row for row, accepted in zip(sources, keep) if accepted]
            result.update(R=R, t=t, filtered_R=filtered_R, filtered_t=filtered_t,
                          source_tag_ids=[tag_id for tag_id, accepted in zip(source_ids, keep) if accepted],
                          source_rms=float(np.sqrt(np.average([row["rms"] ** 2 for row in kept], weights=weights[keep]))),
                          n_views=len({camera for row in kept for camera in row["cameras"]}))
        results.append(result)
    return results, alignment


def unavailable_rigid_reference(candidate_frames, alignment):
    """Export an all-lost track when this body's reference frame is unavailable."""
    reference_id = alignment["reference_tag_id"]
    print(f"ID {reference_id}: reference unavailable; its gripper will be lost", flush=True)
    alignment["reference_available"] = False
    alignment["unobserved_tag_ids"] = [tag_id for tag_id, frames in candidate_frames.items()
                                      if not any(frames)]
    alignment["unaligned_tag_ids"] = sorted(set(candidate_frames) - {reference_id}
                                            - set(alignment["unobserved_tag_ids"]))
    count = sum(len(frame) for frames in candidate_frames.values() for frame in frames)
    report = {"candidate_observations": count, "selected_observations": 0,
              "rejected_observations": count, "unaligned_tag_ids": alignment["unaligned_tag_ids"]}
    return {tag_id: [[] for _ in frames] for tag_id, frames in candidate_frames.items()}, alignment, report


def resolve_rigid_candidates(candidate_frames, tag_results, cameras, args, *, allow_missing_reference=False):
    """Select physical tags using a calibrated layout, retaining duplicate IDs."""
    reference_id = next(iter(tag_results))
    reference_measured = any(row["status"] == "measured" for row in tag_results[reference_id])
    if not reference_measured and not allow_missing_reference:
        raise ValueError(f"Cannot calibrate reference ID {reference_id}: "
                         "record clear common views or choose a visible reference first in --tag-ids")
    alignment = estimate_tag_alignment(tag_results, allow_partial=True,
                                       max_translation=args.alignment_max_translation,
                                       max_rotation_deg=args.alignment_max_rotation)
    if not reference_measured:
        return unavailable_rigid_reference(candidate_frames, alignment)
    reference_alignment = alignment
    if len(alignment["T_reference_tag"]) == 1:
        # The requested reference can itself have a persistent background duplicate.
        # Bootstrap from a consistent target group, then express the result in the
        # requested frame once its correct physical candidate has been calibrated.
        alternatives = [estimate_tag_alignment(tag_results, tag_id, allow_partial=True,
                                               max_translation=args.alignment_max_translation,
                                               max_rotation_deg=args.alignment_max_rotation)
                        for tag_id in tag_results if tag_id != reference_id]
        if alternatives:
            alignment = max([alignment, *alternatives], key=lambda item: len(item["T_reference_tag"]))
    anchors, _ = fuse_tag_results(tag_results, cutoff=args.cutoff, alignment=alignment)
    tag_ids = list(tag_results)
    count = len(anchors)
    discoveries = []
    for tag_id in tag_ids:
        if str(tag_id) in alignment["T_reference_tag"]:
            continue
        rotations, translations, frame_ids = [], [], []
        for index, anchor in enumerate(anchors):
            if anchor["status"] != "measured" or anchor.get("n_views", 0) < 2:
                continue
            for observation in candidate_frames[tag_id][index]:
                if observation["source"] not in ("decoded", "rectified"):
                    continue
                for R, t in monocular_candidates(observation, cameras[observation["camera"]],
                                                 object_points(args.tagsize)):
                    if np.all(np.isfinite(t)) and .03 < np.linalg.norm(t) < 20:
                        rotations.append(anchor["R"].T @ R)
                        translations.append(anchor["R"].T @ (t - anchor["t"]))
                        frame_ids.append(index)
        consensus = rigid_transform_consensus(
            rotations, translations, frame_ids, min_samples=max(3, min(10, count // 10)),
            min_fraction=.15, max_translation=args.alignment_max_translation,
            max_rotation_deg=args.alignment_max_rotation)
        if consensus is None:
            print(f"ID {tag_id}: no reliable rigid calibration; excluded from global pose", flush=True)
            continue
        alignment["T_reference_tag"][str(tag_id)] = consensus["T"].tolist()
        alignment["paths"][str(tag_id)] = [alignment["reference_tag_id"], tag_id]
        discoveries.append({"tag_id": tag_id, "reference_tag_id": alignment["reference_tag_id"],
                            "method": "duplicate_candidate_consensus",
                            "candidate_frames": len(set(frame_ids)),
                            **{key: consensus[key] for key in (
                                "support_frames", "translation_p95_mm", "rotation_p95_deg")}})
        print(f"ID {tag_id}: calibrated from {consensus['support_frames']} consistent candidate frames", flush=True)
    if str(reference_id) not in alignment["T_reference_tag"]:
        if allow_missing_reference:
            return unavailable_rigid_reference(candidate_frames, reference_alignment)
        raise ValueError(f"Cannot calibrate requested reference ID {reference_id}; "
                         "record common views or choose another reference first in --tag-ids")
    if alignment["reference_tag_id"] != reference_id:
        alignment["bootstrap_reference_tag_id"] = alignment["reference_tag_id"]
        T_bootstrap_reference = np.array(alignment["T_reference_tag"][str(reference_id)])
        inverse = np.linalg.inv(T_bootstrap_reference)
        alignment["T_reference_tag"] = {key: (inverse @ value).tolist()
                                        for key, value in alignment["T_reference_tag"].items()}
        reference_path = alignment["paths"][str(reference_id)]
        for key, path in alignment["paths"].items():
            common = 0
            for first, second in zip(reference_path, path):
                if first != second:
                    break
                common += 1
            alignment["paths"][key] = reference_path[common - 1:][::-1] + path[common:]
        alignment["reference_tag_id"] = reference_id
        for anchor in anchors:
            if anchor["status"] != "lost":
                pose = matrix(anchor["R"], anchor["t"]) @ T_bootstrap_reference
                anchor.update(R=pose[:3, :3], t=pose[:3, 3])
    aligned = {int(key) for key in alignment["T_reference_tag"]}
    alignment["unaligned_tag_ids"] = sorted(set(tag_ids) - aligned)
    alignment["candidate_calibrations"] = discoveries
    points = {int(key): object_points(args.tagsize) @ np.array(value)[:3, :3].T + np.array(value)[:3, 3]
              for key, value in alignment["T_reference_tag"].items()}
    selected = {tag_id: [[] for _ in range(count)] for tag_id in tag_ids}
    candidate_count = selected_count = duplicate_groups = 0
    previous, last_time = None, -np.inf
    reliable = [i for i, anchor in enumerate(anchors)
                if anchor["status"] == "measured" and len(anchor["source_tag_ids"]) >= 2]
    for index, anchor in enumerate(anchors):
        all_candidates = [row for tag_id in tag_ids for row in candidate_frames[tag_id][index]]
        observations = [row for row in all_candidates if row["tag_id"] in aligned]
        candidate_count += len(all_candidates)
        groups = {}
        for row in all_candidates:
            key = (row["camera"], row["tag_id"])
            groups[key] = groups.get(key, 0) + 1
        duplicate_groups += sum(n > 1 for n in groups.values())
        prior = None
        unambiguous = not reliable and anchor["status"] == "measured" and all(n == 1 for n in groups.values())
        if index in reliable or unambiguous:
            prior = matrix(anchor["R"], anchor["t"])
        elif anchor["time_s"] - last_time < .2:
            prior = previous
        elif reliable:
            nearest = min(reliable, key=lambda i: abs(anchors[i]["time_s"] - anchor["time_s"]))
            if abs(anchors[nearest]["time_s"] - anchor["time_s"]) < .2:
                # Offline initialization may use a nearby jointly supported frame.
                # A lone seed observation must not validate its own background ID.
                prior = matrix(anchors[nearest]["R"], anchors[nearest]["t"])
        fit = fit_rigid_detections(observations, cameras, points, args.tagsize, alignment, prior,
                                   max_error=args.max_reprojection, allow_single_view=True,
                                   max_hypotheses=2)
        if fit is not None:
            for row in fit["observations"]:
                selected[row["tag_id"]][index].append(row)
            selected_count += len(fit["observations"])
            previous, last_time = matrix(fit["R"], fit["t"]), anchor["time_s"]
        if index % 120 == 0:
            print(f"Selecting rigid tag candidates {index + 1}/{count}", flush=True)
    report = {"candidate_observations": candidate_count, "selected_observations": selected_count,
              "rejected_observations": candidate_count - selected_count,
              "groups_with_multiple_candidates": duplicate_groups,
              "unaligned_tag_ids": alignment["unaligned_tag_ids"]}
    return selected, alignment, report


def export_global_results(output, results, alignment, tag_ids):
    count = len(results)
    raw = np.full((count, 4, 4), np.nan)
    filtered = raw.copy()
    source_mask = np.zeros((count, len(tag_ids)), dtype=bool)
    columns = ["frame", "timestamp_us", "time_s", "status", "reference_tag_id", "n_valid_tags",
               "n_views", "source_rms_px", "source_tag_ids"]
    columns += [f"{prefix}_{axis}" for prefix in ("raw_t_m", "filtered_t_m") for axis in "xyz"]
    columns += [f"{prefix}_{axis}" for prefix in ("raw_q", "filtered_q") for axis in ("x", "y", "z", "w")]
    identity = alignment.get("identity_tag_id")
    if identity is not None:
        columns.append("identity_tag_id")
    previous_quaternions = [None, None]
    with (output / "global_poses.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for index, result in enumerate(results):
            sources = result["source_tag_ids"]
            row = [result["frame"], result["timestamp_us"], result["time_s"], result["status"],
                   alignment["reference_tag_id"], result["n_valid_tags"], result.get("n_views", 0),
                   result.get("source_rms", np.nan), ";".join(map(str, sources))]
            if result["status"] != "lost":
                raw[index] = matrix(result["R"], result["t"])
                filtered[index] = matrix(result["filtered_R"], result["filtered_t"])
                source_mask[index] = [tag_id in sources for tag_id in tag_ids]
                quaternions = []
                for slot, key in enumerate(("R", "filtered_R")):
                    q = Rotation.from_matrix(result[key]).as_quat()
                    if previous_quaternions[slot] is not None and np.dot(q, previous_quaternions[slot]) < 0:
                        q = -q
                    previous_quaternions[slot] = q
                    quaternions.extend(q)
                row += [*result["t"], *result["filtered_t"], *quaternions]
            else:
                row += [np.nan] * 14
            if identity is not None:
                row.append(identity)
            writer.writerow(row)
    np.savez_compressed(output / "global_poses.npz", T_cam0_global_raw=raw,
                        T_cam0_global_filtered=filtered, tag_ids=np.array(tag_ids, dtype=np.int64),
                        reference_tag_id=alignment["reference_tag_id"], source_mask=source_mask,
                        timestamp_us=np.array([row["timestamp_us"] for row in results]),
                        status=np.array([row["status"] for row in results]),
                        **({"identity_tag_id": identity} if identity is not None else {}))
    (output / "tag_alignment.json").write_text(json.dumps(alignment, indent=2) + "\n")
    return {"reference_tag_id": alignment["reference_tag_id"], "calibration": "tag_alignment.json",
            "poses": "global_poses.npz", "assumption": alignment["assumption"]}


def export_tag_results(output, outputs, summaries, global_results=None):
    """Combine the per-tag exports, keeping an explicit ID dimension/column."""
    tag_ids = list(outputs)
    arrays, tables = [], []
    header = None
    for tag_id, directory in outputs.items():
        with np.load(directory / "poses.npz") as payload:
            arrays.append({key: payload[key].copy() for key in payload.files})
        if not np.array_equal(arrays[0]["timestamp_us"], arrays[-1]["timestamp_us"]):
            raise ValueError("Per-tag pose timestamps must match before combining exports")
        with (directory / "poses.csv").open(newline="") as stream:
            reader = csv.reader(stream)
            current_header = next(reader)
            if header is not None and current_header != header:
                raise ValueError("Per-tag pose CSV columns must match")
            header = current_header
            tables.append(list(reader))
    count = len(arrays[0]["timestamp_us"])
    status = np.stack([array["status"] for array in arrays], axis=1)
    global_status, n_valid_tags = aggregate_tag_status(status)
    if global_results is not None:
        global_status = np.asarray([row["status"] for row in global_results])
        n_valid_tags = np.asarray([row["n_valid_tags"] for row in global_results])
    np.savez_compressed(output / "poses.npz", tag_ids=np.array(tag_ids, dtype=np.int64),
                        timestamp_us=arrays[0]["timestamp_us"], status=status,
                        global_status=global_status, n_valid_tags=n_valid_tags,
                        T_cam0_tag_raw=np.stack([a["T_cam0_tag_raw"] for a in arrays], axis=1),
                        T_cam0_tag_filtered=np.stack([a["T_cam0_tag_filtered"] for a in arrays], axis=1))
    with (output / "poses.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["tag_id", "global_status", *header])
        for index in range(count):
            for tag_id, table in zip(tag_ids, tables):
                writer.writerow([tag_id, global_status[index], *table[index]])
    with (output / "global_tracking.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame", "timestamp_us", "time_s", "status", "n_valid_tags",
                         "n_measured_tags", "active_tag_ids"])
        times = arrays[0]["timestamp_us"]
        for index, timestamp in enumerate(times):
            active = ([tag_id for slot, tag_id in enumerate(tag_ids) if status[index, slot] != "lost"]
                      if global_results is None else global_results[index]["source_tag_ids"])
            measured = (int(np.count_nonzero(status[index] == "measured")) if global_results is None
                        else len(active) if global_status[index] == "measured" else 0)
            writer.writerow([index, int(timestamp), (int(timestamp) - int(times[0])) * 1e-6,
                             global_status[index], int(n_valid_tags[index]), measured, ";".join(map(str, active))])
    first = summaries[tag_ids[0]]
    summary = {key: first[key] for key in (
        "recording", "family", "tagsize_m", "reference_frame", "transform_convention",
        "extrinsics_translation_input_unit", "output_translation_unit", "camera_model",
        "timestamp_sync", "limitations",
    )}
    summary.update(
        detector_device=first.get("detector_device", "cpu"),
        tag_ids=tag_ids, frames=count,
        valid_frames=int(np.count_nonzero(global_status != "lost")),
        lost_frames=int(np.count_nonzero(global_status == "lost")),
        coverage_percent=float(np.mean(global_status != "lost") * 100),
        global_measured_frames=int(np.count_nonzero(global_status == "measured")),
        global_flow_only_frames=int(np.count_nonzero(global_status == "flow_only")),
        global_status_rule=("joint fit from identity-associated observations" if global_results is not None
                            else "measured if any tag is measured; otherwise flow_only if any tag is flow_only; otherwise lost"),
        frames_any_tag_valid=int(np.count_nonzero(np.any(status != "lost", axis=1))),
        frames_all_tags_valid=int(np.count_nonzero(np.all(status != "lost", axis=1))),
        tags={str(tag_id): {**{key: summaries[tag_id][key] for key in (
                  "valid_frames", "lost_frames", "decoded_pose_frames", "flow_only_pose_frames",
                  "reprojection_rms_px_median", "reprojection_rms_px_p95",
              )}, "output": str(outputs[tag_id].relative_to(output))} for tag_id in tag_ids},
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def plot_results(output, results, tag_id=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    times = np.array([row["time_s"] for row in results])
    raw = np.array([row.get("t", [np.nan] * 3) for row in results])
    filtered = np.array([row.get("filtered_t", [np.nan] * 3) for row in results])
    figure, axes = plt.subplots(5, 1, figsize=(13, 12), sharex=True, constrained_layout=True)
    for dimension, axis in enumerate(axes[:3]):
        axis.plot(times, raw[:, dimension], alpha=.45, lw=.8, label="joint estimate")
        axis.plot(times, filtered[:, dimension], lw=1.3, label="causal filtered")
        axis.set_ylabel(f"{'XYZ'[dimension]} (m)")
        axis.grid(alpha=.25)
    axes[0].legend()
    axes[3].plot(times, [row.get("rms", np.nan) for row in results], lw=.9)
    axes[3].set_ylabel("reproj RMS (px)")
    axes[4].step(times, [row.get("n_views", 0) for row in results], where="mid")
    axes[4].set_ylabel("camera views")
    axes[4].set_yticks(range(5))
    axes[4].set_xlabel("Recording time (s)")
    prefix = "EGO AprilTag" if tag_id is None else f"Tag ID {tag_id}"
    figure.suptitle(f"{prefix} tracking in cam_0: raw and causal filtered")
    figure.savefig(output / "trajectory.png", dpi=150)
    plt.close(figure)
    valid = [row for row in results if row["status"] != "lost"]
    if valid:
        initial = valid[0]["R"]
        figure, axes = plt.subplots(3, 1, figsize=(13, 8), sharex=True, constrained_layout=True)
        for key, label, alpha in (("R", "joint estimate", .4),
                                  ("filtered_R", "causal filtered", 1.)):
            vectors = np.array([
                np.rad2deg(Rotation.from_matrix(initial.T @ row[key]).as_rotvec())
                if row["status"] != "lost" else [np.nan] * 3 for row in results
            ])
            for dimension, axis in enumerate(axes):
                axis.plot(times, vectors[:, dimension], label=label, alpha=alpha, lw=1.)
                axis.set_ylabel(f"rotvec {'XYZ'[dimension]} (deg)")
                axis.grid(alpha=.25)
        axes[0].legend()
        axes[-1].set_xlabel("Recording time (s)")
        figure.suptitle(f"{prefix}: orientation relative to first valid orientation (rotation vector, not Euler angles)")
        figure.savefig(output / "orientation.png", dpi=150)
        plt.close(figure)


def draw_tracking_status(axis, times, tag_ids, status):
    from matplotlib.colors import ListedColormap

    overall, _ = aggregate_tag_status(status)
    states = np.column_stack([status, overall]).T
    codes = np.zeros(states.shape, dtype=int)
    codes[states == "flow_only"] = 1
    codes[states == "measured"] = 2
    dt = float(np.median(np.diff(times))) if len(times) > 1 else 1 / 30
    edges = np.r_[times[0] - dt / 2, (times[:-1] + times[1:]) / 2, times[-1] + dt / 2]
    axis.pcolormesh(edges, np.arange(len(tag_ids) + 2), codes,
                    cmap=ListedColormap(["#df6661", "#edbb48", "#39a977"]),
                    vmin=0, vmax=2, shading="flat", rasterized=True)
    axis.set_yticks(np.arange(len(tag_ids) + 1) + .5)
    axis.set_yticklabels([f"ID {tag_id}" for tag_id in tag_ids] + ["GLOBAL"])
    axis.invert_yaxis()
    axis.set_xlim(times[0], times[-1] if len(times) > 1 else times[0] + dt)
    axis.set_title("Red: lost | Amber: flow only | Green: measured | GLOBAL: any valid ID", fontsize=10)
    axis.set_xlabel("Recording time (s)")


def draw_global_status(axis, times, status):
    status = np.array(status)
    values = (status != "lost").astype(float)
    estimated = status == "interpolated"
    values[estimated] = .5
    axis.step(times, values, where="mid", color="#16815d", lw=1.4)
    axis.set_yticks([0, .5, 1] if np.any(estimated) else [0, 1])
    axis.set_yticklabels(["LOST", "ESTIMATED", "TRACKING"] if np.any(estimated) else ["LOST", "TRACKING"])
    axis.set_ylim(-.15, 1.15)
    axis.set_xlim(times[0], times[-1] if len(times) > 1 else times[0] + 1 / 30)
    axis.set_xlabel("Recording time (s)")
    axis.grid(alpha=.25)


def plot_tag_results(output, tag_results, global_results=None, reference_id=None):
    """Draw one unified, filtered pose curve per component in the overview."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tag_ids = list(tag_results)
    reference_id = tag_ids[0] if reference_id is None else reference_id
    if global_results is None:
        global_results, _ = fuse_tag_results(tag_results, reference_id)
    times = np.array([row["time_s"] for row in global_results])
    status = np.array([[row["status"] for row in tag_results[tag_id]] for tag_id in tag_ids]).T
    overall = [row["status"] for row in global_results]
    positions = np.array([row.get("filtered_t", [np.nan] * 3) for row in global_results])
    estimated = np.array(overall) == "interpolated"
    figure, axes = plt.subplots(5, 1, figsize=(14, 12), sharex=True, constrained_layout=True,
                                gridspec_kw={"height_ratios": [1, 1, 1, .8, .6]})
    for dimension, axis in enumerate(axes[:3]):
        axis.plot(times, positions[:, dimension], color="#2878b5", lw=1.2)
        if np.any(estimated):
            axis.scatter(times[estimated], positions[estimated, dimension], color="#de8f05", s=18, zorder=3)
        axis.set_ylabel(f"{'XYZ'[dimension]} (m)")
        axis.grid(alpha=.25)
    axes[3].plot(times, [row.get("source_rms", np.nan) for row in global_results], color="#2878b5", lw=.9)
    axes[3].set_ylabel("source RMS (px)")
    axes[3].grid(alpha=.25)
    draw_global_status(axes[4], times, overall)
    note = " | Orange points: interpolated estimates" if np.any(estimated) else ""
    figure.suptitle(f"Unified position in cam_0: reference tag ID {reference_id} (filtered){note}")
    figure.savefig(output / "trajectory.png", dpi=150)
    plt.close(figure)

    figure, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True, constrained_layout=True,
                                gridspec_kw={"height_ratios": [1, 1, 1, .6]})
    valid = [row for row in global_results if row["status"] != "lost"]
    initial = valid[0]["filtered_R"] if valid else np.eye(3)
    vectors = np.array([
        np.rad2deg(Rotation.from_matrix(initial.T @ row["filtered_R"]).as_rotvec())
        if row["status"] != "lost" else [np.nan] * 3 for row in global_results
    ])
    for dimension, axis in enumerate(axes[:3]):
        axis.plot(times, vectors[:, dimension], color="#2878b5", lw=1.2)
        if np.any(estimated):
            axis.scatter(times[estimated], vectors[estimated, dimension], color="#de8f05", s=18, zorder=3)
        axis.set_ylabel(f"rotvec {'XYZ'[dimension]} (deg)")
        axis.grid(alpha=.25)
    draw_global_status(axes[3], times, overall)
    figure.suptitle(f"Unified orientation: reference tag ID {reference_id}, relative to first valid pose (filtered){note}")
    figure.savefig(output / "orientation.png", dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(14, 2.5), constrained_layout=True)
    draw_global_status(axis, times, overall)
    overall = np.array(overall)
    valid_count = int(np.count_nonzero(overall != "lost"))
    if np.any(estimated):
        figure.suptitle(f"Completed poses: {valid_count}/{len(times)} | Image-supported: {valid_count - int(estimated.sum())}"
                        f" | Interpolated estimates: {int(estimated.sum())}")
    else:
        figure.suptitle(f"Overall tracking: {valid_count}/{len(times)} valid frames ({valid_count / len(times):.1%})")
    figure.savefig(output / "tracking_status.png", dpi=150)
    plt.close(figure)
    figure, axis = plt.subplots(figsize=(14, 3), constrained_layout=True)
    draw_tracking_status(axis, times, tag_ids, status)
    figure.savefig(output / "tracking_status_by_id.png", dpi=150)
    plt.close(figure)


def draw_tag_overlay(image, camera, observation, result, tag_id, axes, *, label=None):
    scale = np.array([image.shape[1] / camera.width, image.shape[0] / camera.height])
    color = ((0, 230, 255), (255, 210, 80), (240, 130, 255), (80, 255, 180))[tag_id % 4]
    label_at = None
    if observation is not None:
        corners = np.rint(np.array(observation["corners"]) * scale).astype(np.int32)
        outline = (0, 180, 255) if observation["source"] == "flow" else color
        cv2.polylines(image, [corners], True, outline, 1, cv2.LINE_AA)
        label_at = corners.min(0) + [0, -5]
    if result["status"] != "lost":
        # The causal filter lags image motion; overlay the current-frame fit.
        pixels = project_pose(camera, result["R"], result["t"], axes) * scale
        if np.all(np.isfinite(pixels)) and np.all(np.abs(pixels) < 5000):
            for j, axis_color in enumerate(((0, 0, 255), (0, 255, 0), (255, 0, 0)), 1):
                cv2.line(image, tuple(np.rint(pixels[0]).astype(int)),
                         tuple(np.rint(pixels[j]).astype(int)), axis_color, 2, cv2.LINE_AA)
            if label_at is None:
                label_at = np.rint(pixels[0]).astype(int) + [5, -5]
    if label_at is not None and np.all(label_at >= 0) and np.all(label_at < image.shape[1::-1]):
        position = tuple(np.asarray(label_at, dtype=int))
        label = f"ID {tag_id}" if label is None else label
        cv2.putText(image, label, position, cv2.FONT_HERSHEY_SIMPLEX,
                    .4, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(image, label, position, cv2.FONT_HERSHEY_SIMPLEX,
                    .4, color, 1, cv2.LINE_AA)


def render_tag_video(directory, output, metadata, cameras, tag_frames, tag_results, args, timestamps=None):
    tag_ids = list(tag_results)
    trail = None
    if getattr(args, "trail_seconds", 0.) > 0:
        pose_path = output / ("global_poses.npz" if len(tag_ids) > 1 else "poses.npz")
        with np.load(pose_path) as payload:
            key = "T_cam0_global_raw" if len(tag_ids) > 1 else "T_cam0_tag_raw"
            trail = ReferenceTrail(payload[key], payload["timestamp_us"], payload["status"],
                                   tag_ids[0], args.trail_seconds)
        trail.export(output / "reference_trail.csv")
    results = tag_results[tag_ids[0]]
    status = np.array([[row["status"] for row in tag_results[tag_id]] for tag_id in tag_ids]).T
    global_status, _ = aggregate_tag_status(status)
    width = 640
    height = round(width * cameras["cam_0"].height / cameras["cam_0"].width / 2) * 2
    fps = 1e6 / float(np.median(np.diff(timestamps["cam_0"]))) if timestamps is not None and len(timestamps["cam_0"]) > 1 else 30.
    writer = cv2.VideoWriter(str(output / "tracking_preview.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width * 2, height * 2))
    if not writer.isOpened():
        raise RuntimeError("Cannot open preview video writer")
    # Render streams separately to bound memory and H.264 decoder thread use.
    preview_directory = output / "camera_previews"
    preview_directory.mkdir(exist_ok=True)
    axes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.]]) * args.tagsize * .6
    for camera_id, stream in STREAMS.items():
        cap = cv2.VideoCapture(str(directory / metadata["files"][f"video_{stream}"]))
        camera_writer = cv2.VideoWriter(str(preview_directory / f"{camera_id}.mp4"),
                                        cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if not camera_writer.isOpened():
            raise RuntimeError(f"Cannot open {camera_id} preview writer")
        indices = (range(len(results)) if timestamps is None else
                   matched_frame_indices(timestamps["cam_0"][:len(results)], timestamps[camera_id], args.max_sync_us))
        for index, image in enumerate(read_matched_frames(cap, indices, camera_id)):
            if image is None:
                camera_writer.write(missing_camera_frame(width, height, camera_id))
                continue
            result = results[index]
            image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
            if trail is not None:
                trail.draw(image, cameras[camera_id], index)
            for tag_id in tag_ids:
                found = next((o for o in tag_frames[tag_id][index] if o["camera"] == camera_id), None)
                draw_tag_overlay(image, cameras[camera_id], found,
                                 tag_results[tag_id][index], tag_id, axes)
            cv2.rectangle(image, (0, 0), (640, 70 if len(tag_ids) > 1 else 50), (12, 12, 12), -1)
            cv2.putText(image, f'{camera_id} / {stream} | {result["time_s"]:.2f}s',
                        (10, 19), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(image, "raw axes:", (447, 19), cv2.FONT_HERSHEY_SIMPLEX,
                        .45, (255, 255, 255), 1, cv2.LINE_AA)
            for x, label, color in ((543, "X", (0, 0, 255)), (575, "Y", (0, 255, 0)),
                                    (608, "Z", (255, 0, 0))):
                cv2.putText(image, label, (x, 19), cv2.FONT_HERSHEY_SIMPLEX,
                            .5, color, 1, cv2.LINE_AA)
            if len(tag_ids) > 1:
                states = []
                for tag_id in tag_ids:
                    current = tag_results[tag_id][index]
                    state = "LOST" if current["status"] == "lost" else f'{current["status"]}/{current["n_views"]}v'
                    states.append(f"ID {tag_id}: {state}")
                text = " | ".join(states)
                active = ",".join(str(tag_id) for slot, tag_id in enumerate(tag_ids)
                                  if status[index, slot] != "lost")
                overall = global_status[index]
                global_text = "GLOBAL: LOST" if overall == "lost" else f"GLOBAL: TRACKING ({overall}) | active IDs: {active}"
                cv2.putText(image, global_text, (10, 61), cv2.FONT_HERSHEY_SIMPLEX, .45,
                            (60, 80, 255) if overall == "lost" else (80, 240, 120), 1, cv2.LINE_AA)
            elif result["status"] != "lost":
                t = result["t"]
                text = f'{result["status"]} views={result["n_views"]} xyz(m)={t[0]:.3f},{t[1]:.3f},{t[2]:.3f}'
            else:
                text = 'LOST - no reliable pose'
            cv2.putText(image, text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, .45,
                        (60, 220, 255), 1, cv2.LINE_AA)
            camera_writer.write(image)
        cap.release()
        camera_writer.release()
        print(f"Rendered {camera_id} preview", flush=True)
    captures = {key: cv2.VideoCapture(str(preview_directory / f"{key}.mp4")) for key in STREAMS}
    for index in range(len(results)):
        cells = {}
        for key, capture in captures.items():
            ok, image = capture.read()
            if not ok:
                raise RuntimeError(f"Cannot read preview frame {key}/{index}")
            cells[key] = image
        mosaic = np.vstack((np.hstack((cells["cam_0"], cells["cam_1"])),
                            np.hstack((cells["cam_3"], cells["cam_2"]))))
        writer.write(mosaic)
        if index in (0, len(results) // 2):
            cv2.imwrite(str(output / f"tracking_frame_{index:04d}.jpg"), mosaic)
    writer.release()
    for capture in captures.values():
        capture.release()


def render_video(directory, output, metadata, cameras, frames, results, args):
    render_tag_video(directory, output, metadata, cameras, {args.tag_id: frames},
                     {args.tag_id: results}, args)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path,
                        help="EGOViewer recording directory or standalone Taccap .mcap with camera calibration")
    add_tagsize_options(parser)
    parser.add_argument("--family", default="tag36h11")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                        help="Full-image detector; CUDA requires setup_ego_cuda.sh (poses remain on CPU)")
    tags = parser.add_mutually_exclusive_group()
    tags.add_argument("--tag-id", type=int, help="Track one ID (default: 0)")
    tags.add_argument("--tag-ids", type=int, nargs="+",
                      help="Track multiple rigid IDs; first ID is the reference, e.g. --tag-ids 1 0 2 3")
    add_gripper_options(parser, tags)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/ego_multicam",
                        help="Directory for generated tracking results")
    parser.add_argument("--max-frames", type=int, default=0, help="0 processes the entire recording")
    parser.add_argument("--max-sync-us", type=int, default=1000)
    parser.add_argument("--max-reprojection", type=float, default=2.5)
    parser.add_argument("--alignment-max-translation", type=float, default=.01,
                        help="Maximum tag-layout translation deviation in meters (default: 0.01)")
    parser.add_argument("--alignment-max-rotation", type=float, default=10.,
                        help="Maximum tag-layout rotation deviation in degrees (default: 10)")
    parser.add_argument("--flow-max-frames", type=int, default=15,
                        help="Maximum frames tracked without decoding; flow-only poses require two views")
    parser.add_argument("--cutoff", type=float, default=4., help="Minimum causal filter cutoff, Hz")
    parser.add_argument("--no-filter", action="store_true", help="Skip pose smoothing")
    parser.add_argument("--reuse-detections", action="store_true")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--trail-seconds", type=float, default=0., help="Reference tag motion trail duration; 0 disables")
    args = parser.parse_args(argv)
    args.grippers = parse_gripper_groups(parser, args)
    args.tagsizes = parse_tagsizes(parser, args)
    if args.tag_id is None:
        args.tag_id = 0
    if args.max_frames < 0:
        parser.error("max-frames must be nonnegative")
    tag_ids = args.tag_ids if args.tag_ids is not None else [args.tag_id]
    if args.flow_max_frames < 0 or min(tag_ids) < 0 or args.max_sync_us < 0:
        parser.error("flow-max-frames, tag-id and max-sync-us must be nonnegative")
    if len(set(tag_ids)) != len(tag_ids):
        parser.error("tag-ids must not contain duplicates")
    if not np.isfinite(args.trail_seconds) or args.trail_seconds < 0:
        parser.error("trail-seconds must be a nonnegative finite number")
    if any(not np.isfinite(value) or value <= 0 for value in (
            args.cutoff, args.max_reprojection, args.alignment_max_translation, args.alignment_max_rotation)):
        parser.error("cutoff, max-reprojection and alignment tolerances must be positive finite values")
    return args


def track_group(args, outputs, metadata, cameras, timestamps, observations, candidates, *, association=None):
    tag_ids = list(outputs)
    started = time.monotonic()
    if len(tag_ids) > 1 and association is None:
        print(f"Reference ID {tag_ids[0]}; retaining duplicate candidates for rigid-layout selection", flush=True)
    limit = min(len(timestamps["cam_0"]), args.max_frames or len(timestamps["cam_0"]))
    frames, results, summaries = {}, {}, {}
    alignment, selection_report, global_results = None, None, None
    if association is not None:
        frames, alignment, selection_report, global_results = association
    else:
        for tag_id in outputs:
            tag_args = argparse.Namespace(**{**vars(args), "tag_id": tag_id})
            print(f"Solving seed tag ID {tag_id}", flush=True)
            frames[tag_id] = associate_frames(observations[tag_id], timestamps, args.max_sync_us, limit)
            results[tag_id] = solve_sequence(frames[tag_id], timestamps, cameras, tag_args)
        if len(tag_ids) > 1:
            candidate_frames = {tag_id: associate_frames(candidates[tag_id], timestamps, args.max_sync_us, limit)
                                for tag_id in tag_ids}
            frames, alignment, selection_report = resolve_rigid_candidates(
                candidate_frames, results, cameras, args, allow_missing_reference=bool(args.grippers))
    if len(tag_ids) > 1:
        for tag_id in tag_ids:
            tag_args = argparse.Namespace(**{**vars(args), "tag_id": tag_id})
            print(f"Solving selected target ID {tag_id}", flush=True)
            results[tag_id] = solve_sequence(frames[tag_id], timestamps, cameras, tag_args)
        # Export counts for selected target observations, rather than seed tracks.
        observations = {tag_id: {camera_id: [None] * len(times) for camera_id, times in timestamps.items()}
                        for tag_id in tag_ids}
        for tag_id in tag_ids:
            for frame in frames[tag_id]:
                for row in frame:
                    observations[tag_id][row["camera"]][row["frame"]] = row
    for tag_id, output in outputs.items():
        tag_args = argparse.Namespace(**{**vars(args), "tag_id": tag_id})
        if len(tag_ids) > 1:
            for camera_id, selected in observations[tag_id].items():
                (output / f"selected_observations_{camera_id}.json").write_text(json.dumps({"frames": selected}))
        summaries[tag_id] = export_results(output, results[tag_id], cameras, timestamps,
                                           observations[tag_id], tag_args)
        plot_results(output, results[tag_id], tag_id=tag_id)
    summary = (export_tag_results(args.output, outputs, summaries, global_results)
               if len(tag_ids) > 1 else summaries[tag_ids[0]])
    if len(tag_ids) > 1:
        if global_results is None:
            global_results, alignment = fuse_tag_results(results, cutoff=args.cutoff, alignment=alignment)
        summary["global_pose"] = export_global_results(args.output, global_results, alignment, tag_ids)
        summary["candidate_selection"] = selection_report
        summary["max_sync_us"] = args.max_sync_us
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        plot_tag_results(args.output, results, global_results, alignment["reference_tag_id"])
    if not args.no_video and not args.grippers:
        render_tag_video(args.recording, args.output, metadata, cameras, frames, results, args, timestamps)
    report = {"frames": summary["frames"], "elapsed_s": round(time.monotonic() - started, 1),
              "output": str(args.output)}
    if len(tag_ids) == 1:
        report.update(valid=summary["valid_frames"], rms_median_px=summary["reprojection_rms_px_median"])
    else:
        report["global"] = {"valid": summary["valid_frames"], "lost": summary["lost_frames"],
                            "coverage_percent": round(summary["coverage_percent"], 2)}
        report["tags"] = {str(tag_id): {"valid": summaries[tag_id]["valid_frames"],
                                       "rms_median_px": summaries[tag_id]["reprojection_rms_px_median"]}
                          for tag_id in tag_ids}
    print(json.dumps(report, indent=2), flush=True)


def main(argv=None):
    args = parse_args(argv)
    if args.no_filter:
        args.cutoff = None
    try:
        metadata, cameras, timestamps = load_recording(args.recording)
    except (ValueError, OSError) as error:
        raise SystemExit(f"error: {error}") from None
    groups = args.grippers or {"": args.tag_ids if args.tag_ids is not None else [args.tag_id]}
    outputs = {name: {tag_id: args.output / name / f"tag_{tag_id}" if len(ids) > 1 else args.output
                      for tag_id in ids} for name, ids in groups.items()}
    all_outputs = {tag_id: output for paths in outputs.values() for tag_id, output in paths.items()}
    detection_outputs = ({tag_id: args.output / "detections" / f"tag_{tag_id}" for tag_id in all_outputs}
                         if args.shared_gripper_tags else all_outputs)
    for output in set(detection_outputs.values()).union(output for paths in outputs.values() for output in paths.values()):
        output.mkdir(parents=True, exist_ok=True)
    candidates = {}
    observations = collect_tag_observations(args.recording, detection_outputs, metadata, cameras, timestamps, args,
                                           candidate_observations=candidates, decoded_only=args.shared_gripper_tags)
    associations = {}
    if args.shared_gripper_tags:
        from ego_shared_grippers import associate_grippers

        limit = min(len(timestamps["cam_0"]), args.max_frames or len(timestamps["cam_0"]))
        frames = {tag_id: associate_frames(rows, timestamps, args.max_sync_us, limit)
                  for tag_id, rows in candidates.items()}
        associations = associate_grippers(frames, groups, cameras, timestamps["cam_0"], args,
                                           serial=metadata.get("device", {}).get("serial_number"))
    for name, ids in groups.items():
        if name:
            print(f"Solving {name} gripper: IDs {', '.join(map(str, ids))}", flush=True)
        group_args = argparse.Namespace(**{**vars(args), "output": args.output / name,
                                          "tagsize": args.tagsizes[name]})
        track_group(group_args, outputs[name], metadata, cameras, timestamps, observations, candidates,
                    association=associations.get(name))
    if args.grippers and not args.no_video:
        from render_ego_recovery import render

        render(args.output, trail_seconds=args.trail_seconds, dual_grippers=True)


if __name__ == "__main__":
    main()

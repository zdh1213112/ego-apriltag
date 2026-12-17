"""Offline joint refinement of rigid tag trajectories with optional head rotation."""

import json
from pathlib import Path

import numpy as np
import yaml
from scipy.integrate import cumulative_trapezoid
from scipy.sparse import bsr_matrix, diags, eye, kron
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

from ego_bracket_images import face_points
from ego_mcap import recording_parts
from estimate_ego_exposure_clock import head_gyro


def camera_rotations(recording, metadata, stamps, profile):
    """Integrate gyro increments for the matching rig only, never extrapolate across IMU gaps."""
    files = metadata.get("files", {})
    offset = (profile or {}).get("exposure_offset_ms")
    if offset is None or not recording.is_dir() or not {"calibration_imu", "recording"} <= files.keys():
        return None
    try:
        text = (recording / files["calibration_imu"]).read_text().replace("%YAML:1.0", "")
        calibration = yaml.safe_load(text)["cam0"]
        basis = np.asarray(calibration["T_cam_imu"], dtype=float)[:3, :3]
        if (basis.shape != (3, 3) or not np.allclose(basis.T @ basis, np.eye(3), atol=1.e-4)
                or np.linalg.det(basis) < 0):
            return None
        shift = float(calibration["timeshift_cam_imu"]) + float(offset)*.001
        if not np.isfinite(shift) or abs(shift) > .05:
            return None
        times, rates = head_gyro(recording_parts(recording, files["recording"]))
    except (OSError, KeyError, ValueError, TypeError, IndexError, yaml.YAMLError):
        return None
    t = (times - stamps[0]*1000)*1.e-9
    image_times = (stamps-stamps[0])*1.e-6 + shift
    # The first exposure can predate the gyro stream. Use the first measured
    # orientation as the arbitrary origin and skip incomplete boundary intervals.
    if (t[0] > image_times[1] or t[-1] < image_times[-2] or np.max(np.diff(t)) > .01
            or not np.isfinite(rates).all()):
        return None
    integral = cumulative_trapezoid(rates @ basis.T, t, axis=0, initial=0)
    angles = np.column_stack([np.interp(image_times, t, axis) for axis in integral.T])
    steps = Rotation.from_rotvec(np.diff(angles, axis=0)).as_matrix()
    result = np.empty((len(stamps), 3, 3))
    result[0] = np.eye(3)
    for i, step in enumerate(steps):
        result[i+1] = result[i] @ step
    return result


def corner_terms(rows, tracking_dir, cameras, points, stamps, valid, sync_us, max_error):
    """Accumulate robust reprojection normal equations in mm and centiradians."""
    n = len(rows)
    normal, rhs = np.zeros((n, 6, 6)), np.zeros((n, 6))
    support = np.zeros((n, len(cameras)), dtype=bool)
    for k, (name, cam) in enumerate(cameras.items()):
        for tag, local in points.items():
            path = tracking_dir / f"tag_{tag}" / f"selected_observations_{name}.json"
            if not path.is_file():
                continue
            frames = json.loads(path.read_text())["frames"]
            ids = np.array([i for i, hit in enumerate(frames[:n]) if hit and valid[i]
                            and rows[i]["status"] == "measured" and hit["camera"] == name
                            and hit["tag_id"] == tag and hit["source"] == "decoded" and hit["hamming"] == 0
                            and abs(hit["timestamp_us"]-stamps[i]) <= sync_us], dtype=int)
            if not len(ids):
                continue
            observed = np.array([frames[i]["corners"] for i in ids])
            arms = local @ np.stack([rows[i]["filtered_R"].T for i in ids])
            xyz = arms + np.stack([rows[i]["filtered_t"] for i in ids])[:, None]
            camera_xyz = xyz @ cam.R.T + cam.t
            residual = observed - cam.project(camera_xyz)
            rms = np.sqrt(np.mean(residual**2, axis=(1, 2)))
            keep = rms <= min(1.5, max_error)
            if not keep.any():
                continue
            ids, camera_xyz = ids[keep], camera_xyz[keep]
            # Central differences of KB projection also work beyond 90 degrees.
            jac = np.stack([(cam.project(camera_xyz+d) - cam.project(camera_xyz-d))*500
                            for d in cam.R.T*1.e-6], axis=-1)
            angular = 10*np.cross(arms[keep, :, None, :], jac)
            design = np.concatenate((jac, angular), axis=-1).reshape(len(ids), 8, 6)
            weights = 1/(1+(rms[keep]/.8)**2)
            normal[ids] += (design.transpose(0, 2, 1) @ design)*weights[:, None, None]
            rhs[ids] += np.einsum("nji,nj->ni", design, residual[keep].reshape(-1, 8))*weights[:, None]
            support[ids, k] = True
    return normal, rhs, support.sum(axis=1) >= 3


def solve_segment(positions, rotations, basis, views, normal, rhs, supported):
    """One damped Gauss-Newton step with a robust constant-acceleration prior."""
    n = len(views)
    xyz = np.einsum("nij,nj->ni", basis, positions)*1000
    orientation = basis @ rotations
    angular = Rotation.from_matrix(orientation[1:] @ orientation[:-1].transpose(0, 2, 1)).as_rotvec()*100
    jerk = np.diff(np.column_stack((np.diff(xyz, axis=0), angular)), n=2, axis=0)
    weights = .08/(1+(jerk/[4., 4., 4., 5., 5., 5.])**2)
    difference = diags([np.full(n-3, k) for k in (-1., 3., -3., 1.)], range(4), shape=(n-3, n))
    design = kron(difference, eye(6), format="csr")
    transform = np.zeros((n, 6, 6))
    transform[:, :3, :3] = transform[:, 3:, 3:] = basis
    scale = .3*supported
    blocks = transform @ (normal*scale[:, None, None]) @ transform.transpose(0, 2, 1)
    blocks += np.eye(6)*np.clip(views/4, .35, 1)[:, None, None]**2
    lhs = bsr_matrix((blocks, np.arange(n), np.arange(n+1)), shape=(6*n, 6*n)).tocsr()
    lhs += design.T @ diags(weights.ravel()) @ design
    target = np.einsum("nij,nj->ni", transform, rhs)*scale[:, None]
    delta = spsolve(lhs, target.ravel() - design.T @ (weights*jerk).ravel()).reshape(n, 6)
    delta = np.einsum("nji,nj->ni", transform, delta)
    for part, limit in ((delta[:, :3], .5), (delta[:, 3:], np.deg2rad(.25)*100)):
        part *= np.minimum(1, limit/np.maximum(np.linalg.norm(part, axis=1), 1.e-12))[:, None]
    return delta


def refine_visual_inertial(rows, tracking_dir, context, tracking, layout, profile, excluded, sync_us, max_error):
    """Update filtered poses only. Never synthesize an observation or bridge a missing frame."""
    report = dict(gyro=False, refined=0, multiview=0)
    if len(rows) < 4 or not layout.get("T_reference_tag"):
        return report
    metadata, cameras, _ = context
    stamps = np.array([r["timestamp_us"] for r in rows], dtype=np.int64)
    valid = np.array([i not in excluded and r["status"] in ("measured", "flow_only") and r["n_views"] > 0
                      and r.get("layout_variant") != "validated" for i, r in enumerate(rows)])
    ids = np.flatnonzero(valid)
    if len(ids) < 4:
        return report
    period = np.median(np.diff(stamps))
    # The motion prior is defined per sample for the 30 and 60 Hz camera modes.
    if not (15000 <= period <= 18000 or 30000 <= period <= 36000):
        return report
    points = face_points(layout, tracking["tagsize_m"])[1]
    normal, rhs, supported = corner_terms(rows, tracking_dir, cameras, points, stamps, valid, sync_us, max_error)
    basis = camera_rotations(Path(tracking["recording"]), metadata, stamps, profile)
    report["gyro"] = basis is not None
    if basis is None:
        basis = np.broadcast_to(np.eye(3), (len(rows), 3, 3))
    breaks = (np.diff(ids) != 1) | (np.abs(np.diff(stamps[ids])-period) > .05*period)
    for seg in np.split(ids, np.flatnonzero(breaks)+1):
        if len(seg) < 4:
            continue
        pos = np.stack([rows[i]["filtered_t"] for i in seg])
        rot = np.stack([rows[i]["filtered_R"] for i in seg])
        views = np.array([rows[i]["n_views"] for i in seg])
        dx = solve_segment(pos, rot, basis[seg], views, normal[seg], rhs[seg], supported[seg])
        if not np.isfinite(dx).all():
            continue
        # Ignore small numerical changes to well-constrained poses.
        translate = np.linalg.norm(dx[:, :3], axis=1) >= .2
        rotate = np.linalg.norm(dx[:, 3:], axis=1) >= np.deg2rad(.1)*100
        updated = Rotation.from_rotvec(dx[:, 3:]*.01).as_matrix() @ rot
        for j, i in enumerate(seg):
            if translate[j]:
                rows[i]["filtered_t"] = pos[j] + dx[j, :3]*.001
            if rotate[j]:
                rows[i]["filtered_R"] = updated[j]
        report["refined"] += int(np.count_nonzero(translate | rotate))
        report["multiview"] += int(supported[seg].sum())
    return report

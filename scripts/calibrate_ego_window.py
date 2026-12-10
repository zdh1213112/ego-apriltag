#!/usr/bin/env python3
"""Fit relative-camera corrections from decoded gripper tags and verify them on unused frames."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from ego_blurred_faces import fit_corners
from ego_window_recovery import camera_signature, checking_cameras, relative_cameras
from track_ego_apriltag import load_recording, matched_frame_indices, object_points, project_pose, rigid_fit, triangulate


def tag_samples(track, stamp, clock, size_by_tag, recording, tolerance):
    samples = []
    for tag in size_by_tag:
        pixels = np.full((len(stamp),4,4,2),np.nan)
        for k in range(4):
            name = f"cam_{k}"
            path = track/"detections"/f"tag_{tag}"/f"observations_{name}.json"
            payload = json.loads(path.read_text())
            config = payload["config"]
            if (Path(config["recording"]).resolve() != recording.resolve() or config["id"] != tag
                    or config["family"] != "tag36h11"):
                raise ValueError(f"Detection cache mismatch in {path}")
            candidates = payload["candidates"]
            for i,j in enumerate(matched_frame_indices(stamp, clock[name], tolerance)):
                if j < 0 or j >= len(candidates) or len(candidates[j]) != 1:
                    continue
                hit = candidates[j][0]
                if hit["source"] == "decoded" and hit["hamming"] == 0 and hit["margin"] >= 50:
                    if hit["timestamp_us"] != clock[name][j] or hit["camera"] != name or hit["tag_id"] != tag:
                        raise ValueError(f"Detection identity or time mismatch in {path}")
                    pixels[i,k] = hit["corners"]
        for i in range(1,len(stamp)-1):
            visible = np.isfinite(pixels[i,:,0,0])
            shared = visible & np.isfinite(pixels[i-1,:,0,0]) & np.isfinite(pixels[i+1,:,0,0])
            if visible.sum() < 3 or shared.sum() < 2:
                continue
            span = (stamp[i+1]-stamp[i-1])*1.e-6
            velocity = (pixels[i+1,shared]-pixels[i-1,shared])/span
            speed = float(np.sqrt(2*np.mean(velocity**2,axis=(1,2))).max())
            samples.append((i, tag, speed, pixels[i]))
    return samples


def fit_relative_geometry(cameras, samples, size_by_tag, serial):
    signature = camera_signature(cameras)
    which, camera_ids, observed, initial, objects = [], [], [], [], []
    for _,tag,_,pixels in samples:
        hits = [dict(camera=f"cam_{k}",corners=q) for k,q in enumerate(pixels) if np.isfinite(q).all()]
        try:
            xyz = triangulate(hits,cameras)
        except (ValueError, np.linalg.LinAlgError):
            continue
        points = object_points(size_by_tag[tag])
        rot, center = rigid_fit(points, xyz)
        group = len(objects)
        objects.append(points)
        initial.extend([*Rotation.from_matrix(rot).as_rotvec(),*center])
        for hit in hits:
            observed.append(hit["corners"])
            which.append(group)
            camera_ids.append(int(hit["camera"][-1]))
    if len(objects) < 20 or len(set(camera_ids)) != 4:
        raise ValueError("Need slow multi-view squares covering all four cameras to estimate relative geometry")
    which, camera_ids, observed, objects = map(np.asarray, (which,camera_ids,observed,objects))
    design = lil_matrix((len(observed)*8+18,18+len(initial)),dtype=int)
    for i,(group,cam_id) in enumerate(zip(which,camera_ids)):
        design[i*8:i*8+8,18+group*6:18+group*6+6] = 1
        if cam_id:
            design[i*8:i*8+8,(cam_id-1)*6:cam_id*6] = 1
    design[-18:,:18] = np.eye(18)
    prior = np.tile([.008]*3+[.003]*3,3)
    def residual(vector):
        rig = relative_cameras(cameras,vector[:18])
        poses = vector[18:].reshape(-1,6)
        xyz = objects @ Rotation.from_rotvec(poses[:,:3]).as_matrix().transpose(0,2,1)+poses[:,None,3:]
        errors = np.zeros_like(observed)
        for k in range(4):
            selected = camera_ids==k
            cam = rig[f"cam_{k}"]
            errors[selected] = cam.project(xyz[which[selected]]@cam.R.T+cam.t)-observed[selected]
        return np.r_[errors.ravel(), vector[:18]/prior]
    fit = least_squares(residual,np.r_[np.zeros(18),initial],jac_sparsity=design.tocsr(),loss="soft_l1",
                        f_scale=.45,x_scale="jac",ftol=1.e-6,max_nfev=180)
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError(f"Relative geometry did not converge: {fit.message}")
    return dict(format=1,serial=serial,camera_signature=signature,parameters=fit.x[:18].tolist(),sample_count=len(objects))


def heldout_errors(cameras, samples, size_by_tag):
    errors = []
    for _,tag,_,pixels in samples:
        use = [dict(tag_id=tag,camera=f"cam_{k}",corners=pixels[k],source="decoded") for k in (0,1)]
        points = object_points(size_by_tag[tag])
        try:
            rot,center = rigid_fit(points,triangulate(use,cameras))
        except (ValueError,np.linalg.LinAlgError):
            return None
        seed = np.eye(4)
        seed[:3,:3],seed[:3,3] = rot,center
        fitted = fit_corners(use,cameras,{tag:points},seed)
        if fitted is None:
            return None
        pose = fitted[0]
        for k in (2,3):
            if np.isfinite(pixels[k]).all():
                diff = project_pose(cameras[f"cam_{k}"],pose[:3,:3],pose[:3,3],points)-pixels[k]
                errors.append(np.sqrt(np.mean(diff**2)))
    return np.percentile(errors,[50,95]).tolist() if errors else None


def calibrate(results):
    summaries, tracks = [], []
    for side in ("left","right"):
        source = results/side
        report = json.loads((source/"summary.json").read_text())
        folder = Path(report.get("original_results",source))
        tracks.append(folder)
        summaries.append(json.loads((folder/"summary.json").read_text()))
    left,right = summaries
    if (tracks[0].parent != tracks[1].parent or left["recording"] != right["recording"]
            or left["family"] != "tag36h11" or right["family"] != left["family"]
            or not set(left["tag_ids"]).isdisjoint(right["tag_ids"])):
        raise ValueError("Expected a dual-gripper tracking run with disjoint tag36h11 IDs")
    rec = Path(left["recording"])
    metadata, cameras, clock = load_recording(rec)
    serial = metadata.get("device",{}).get("serial_number")
    if not serial:
        raise ValueError("The recording needs a device serial number to bind a camera calibration")
    size_by_tag = {tag:r["tagsize_m"] for r in summaries for tag in r["tag_ids"]}
    with np.load(tracks[0]/"global_poses.npz") as a, np.load(tracks[1]/"global_poses.npz") as b:
        stamp = a["timestamp_us"]
        if not np.array_equal(stamp,b["timestamp_us"]) or not np.array_equal(stamp,clock["cam_0"][:len(stamp)]):
            raise ValueError("Calibration and tracking timestamps differ")
    samples = tag_samples(tracks[0].parent,stamp,clock,size_by_tag,rec,left.get("max_sync_us",1000))
    split = 2*len(stamp)//3
    train = [s for s in samples if s[0]<split and s[0]%3==0 and s[2]<35]
    rng = np.random.default_rng(1427)
    train = [train[i] for i in rng.choice(len(train),min(420,len(train)),replace=False)]
    profile = fit_relative_geometry(cameras,train,size_by_tag,serial)
    corrected = checking_cameras(cameras,profile,serial)
    test = [s for s in samples if s[0]>=split and np.isfinite(s[3][:2]).all()]
    test = test[::max(1,len(test)//300)]
    before,after = (heldout_errors(c,test,size_by_tag) for c in (cameras,corrected))
    if before is None or after is None or len(test)<20 or np.any(np.asarray(after)>=before):
        raise ValueError(f"Insufficient improvement in held-out side-view errors: {before} -> {after}")
    return dict(profile,training_recording=str(rec.resolve()),training_end_frame_exclusive=split,
                heldout_samples=len(test),heldout_px_before=before,heldout_px_after=after)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results",type=Path,help="Existing dual-gripper tracking results for a calibration recording")
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    profile = calibrate(args.results)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(profile,indent=2,allow_nan=False)+"\n")
    print(f"Side-view P95 {profile['heldout_px_before'][1]:.3f} -> {profile['heldout_px_after'][1]:.3f} px")

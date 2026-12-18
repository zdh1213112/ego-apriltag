#!/usr/bin/env python3
"""Map a TacCap 2 reference tag trajectory to the nominal fixed TCP in cam_0."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import re
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


def origin(node):
    result = np.eye(4)
    item = node.find("origin")
    if item is not None:
        result[:3, 3] = np.array(item.get("xyz", "0 0 0").split(), float)
        result[:3, :3] = Rotation.from_euler("xyz", np.array(item.get("rpy", "0 0 0").split(), float)).as_matrix()
    return result


def model(asset, side):
    manifest = json.loads((asset / "asset.json").read_text())
    if manifest["id"] != "xense.taccap2.master.v2026.12.10" or manifest["units"]["length"] != "m":
        raise ValueError("Expected the 2026.12.10 native detector frames in metres")
    path = asset / manifest["entrypoints"][side+"-apriltag36h11"]
    root = ET.parse(path)
    fixed = {j.find("child").get("link"): origin(j) for j in root.findall("joint")
             if j.get("type") == "fixed" and j.find("parent").get("link") == side+"_base_link"}
    tcp = fixed[side+"_eef_link"]
    tags = {}
    for link in root.findall("link"):
        name = link.get("name")
        if not name.startswith("plate"):
            continue
        ids = {int(m[1]) for mesh in link.findall("visual/geometry/mesh")
               if (m := re.search(r"/tag-(\d+)-(black|white)\.stl$", mesh.get("filename")))}
        if len(ids) != 1 or ids.intersection(tags):
            raise ValueError(f"Cannot uniquely identify plate {name}")
        tag = ids.pop()
        base_tag = fixed[name]
        tag_tcp = np.linalg.inv(base_tag) @ tcp
        tags[tag] = dict(link=name, base_from_tag=base_tag.tolist(), tag_from_tcp=tag_tcp.tolist(),
                         tcp_from_tag=np.linalg.inv(tag_tcp).tolist(), distance_mm=1000*np.linalg.norm(tag_tcp[:3, 3]))
    if len(tags) != 4:
        raise ValueError("Expected four printed tags on each gripper")
    return dict(urdf=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                tcp_link=side+"_eef_link", base_from_tcp=tcp.tolist(), tags=tags)


def xyzq(poses):
    valid = np.isfinite(poses).all(axis=(1, 2))
    result = np.full((len(poses), 7), np.nan)
    if valid.any():
        quat = Rotation.from_matrix(poses[valid, :3, :3]).as_quat()
        quat[1:] *= np.cumprod(np.where((quat[1:]*quat[:-1]).sum(1) < 0, -1, 1))[:, None]
        result[valid, :3], result[valid, 3:] = poses[valid, :3, 3], quat
    return result


def export(tracking, asset, out):
    out.mkdir(parents=True, exist_ok=True)
    info = dict(convention="a_from_b maps p_b to p_a. Column vectors, metres. TCP = fixed eef_link at closure.",
                tracking=str(tracking.resolve()), hands={})
    times = None
    for side in ("left", "right"):
        hand = model(asset, side)
        source = tracking/side
        with np.load(source/"global_poses.npz", allow_pickle=False) as a:
            ref = int(a["reference_tag_id"].item())
            stamps, status = a["timestamp_us"], a["status"]
            if times is not None and not np.array_equal(times, stamps):
                raise ValueError("Left and right timestamp sets differ")
            times = stamps
            if ref not in hand["tags"] or np.any(np.diff(stamps) <= 0):
                raise ValueError(f"Unexpected tag or time series on {side}")
            layout = json.loads((source/"tag_alignment.json").read_text())
            if not (layout["reference_available"] and layout["identity_confirmed"] and layout["reference_tag_id"] == ref):
                raise ValueError(f"Unconfirmed tag on {side}")
            hand["reference_tag_id"] = ref
            tag = hand["tags"][ref]
            x = np.array(tag["tag_from_tcp"])
            payload = {k: a[k] for k in ("timestamp_us", "status", "pose_source", "exposure_timestamp_us") if k in a}
            payload.update(reference_tag_id=ref, tag_from_tcp=x, base_from_tcp=hand["base_from_tcp"])
            for stream in ("raw", "filtered"):
                poses = a["T_cam0_global_"+stream].copy()
                poses[status == "lost"] = np.nan
                if not np.isfinite(poses[status != "lost"]).all():
                    raise ValueError(f"Invalid {stream} input pose")
                payload["cam0_from_tag_"+stream] = poses
                payload["cam0_from_tcp_"+stream] = poses @ x
                payload["cam0_from_base_"+stream] = poses @ np.linalg.inv(tag["base_from_tag"])
                np.testing.assert_allclose(payload["cam0_from_base_"+stream] @ hand["base_from_tcp"],
                                           payload["cam0_from_tcp_"+stream], rtol=0, atol=1e-12)
        info["hands"][side] = hand
        np.savez_compressed(out/(side+".npz"), **payload)
        pose = xyzq(payload["cam0_from_tcp_filtered"])
        with (out/(side+".csv")).open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow("frame timestamp_us time_s status pose_source reference_tag_id x_m y_m z_m qx qy qz qw".split())
            for i, t in enumerate(stamps):
                writer.writerow([i, t, (t-stamps[0])*1e-6, status[i], payload["pose_source"][i], ref, *pose[i]])
    (out/"extrinsics.json").write_text(json.dumps(info, indent=2, allow_nan=False)+"\n")
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tracking", type=Path)
    parser.add_argument("--asset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    opts = parser.parse_args()
    export(opts.tracking, opts.asset, opts.output)

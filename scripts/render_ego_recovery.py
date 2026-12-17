#!/usr/bin/env python3
"""Render saved EGO poses, without running detection again."""

import argparse
from contextlib import contextmanager
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import shutil
import subprocess

import cv2
import numpy as np

from track_ego_apriltag import (
    STREAMS, draw_tag_overlay, load_recording, matched_frame_indices, missing_camera_frame, object_points,
    project_pose, read_matched_frames,
)
from ego_trails import ReferenceTrail


GRIPPER_COLORS = {"left": (255, 220, 40), "right": (230, 80, 255)}


@dataclass
class PreviewTrack:
    recording: Path
    rows: list
    poses: np.ndarray
    timestamps: np.ndarray
    transforms: dict
    tagsize: float
    reference: int
    max_sync_us: int
    trail: ReferenceTrail | None
    identity: int | None = None
    identity_confirmed: bool = False
    pose_stream: str = "raw"
    validated_transforms: dict | None = None

    def frame_transforms(self, index):
        if self.rows[index].get("layout_variant") == "validated":
            if self.validated_transforms is None:
                raise ValueError("A selected pose needs its validated tag layout")
            return self.validated_transforms
        return self.transforms


@contextmanager
def h264_writer(path, width, height, fps):
    process = subprocess.Popen([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
        "-r", f"{fps:.8f}", "-i", "pipe:0", "-an", "-c:v", "libx264",
        "-preset", "veryfast", "-crf", "20", "-threads", "2",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
    ], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        yield process.stdin
    except BaseException:
        process.terminate()
        process.stdin.close()
        process.stdin = None
        process.communicate()
        raise
    else:
        process.stdin.close()
        process.stdin = None
        _, error = process.communicate()
        if process.returncode:
            raise RuntimeError(f"Video encoding failed: {error.decode(errors='replace')}")


def draw_projected_tags(image, camera, status, pose, transforms, size, color, prefix=""):
    if status == "lost":
        return
    axes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.]]) * size * .6
    scale = np.array([image.shape[1] / camera.width, image.shape[0] / camera.height])
    points = object_points(size)
    for tag_id, offset in transforms.items():
        tag_pose = pose @ offset
        center = camera.R @ tag_pose[:3, 3] + camera.t
        normal = camera.R @ tag_pose[:3, 2]
        # +Z points into the printed plane; omit its back-facing side.
        if np.dot(normal, center) <= 0:
            continue
        corners = project_pose(camera, tag_pose[:3, :3], tag_pose[:3, 3], points) * scale
        if not np.isfinite(corners).all() or np.max(np.abs(corners)) >= 5000:
            continue
        if (np.any(corners.max(axis=0) < 0)
                or np.any(corners.min(axis=0) >= image.shape[1::-1])):
            continue
        cv2.polylines(image, [np.rint(corners).astype(np.int32)], True,
                      (0, 190, 255) if status == "interpolated" else color, 1, cv2.LINE_AA)
        draw_tag_overlay(image, camera, None, {"status": status, "R": tag_pose[:3, :3],
                                              "t": tag_pose[:3, 3]}, tag_id, axes, label=f"{prefix}ID {tag_id}")


def draw_recovered_frame(image, camera, row, pose, transforms, size):
    status, source = row["status"], row["pose_source"]
    estimated = status == "interpolated"
    color = (0, 190, 255) if estimated else ((60, 80, 255) if status == "lost" else (80, 240, 120))
    draw_projected_tags(image, camera, status, pose, transforms, size, (180, 220, 180))
    source_names = {"original": "original", "original_unverified": "original / unverified",
                    "bidirectional_tag_flow": "bidirectional tag flow", "relative_tag_flow": "measured-anchor tag flow",
                    "exposure_tag_flow": "exposure-verified tag flow",
                    "blurred_face_multiview": "blurred faces / multiview",
                    "calibrated_face_multiview": "calibrated multiview check",
                    "recording_face_multiview": "multiview check",
                    "bidirectional_face_multiview": "bidirectional faces / cross-checked",
                    "rigid_face_multiview": "multiview / rigid tag layout",
                    "anchored_face_multiview": "multiview / visual anchors",
                    "face_consensus_multiview": "multiview / verified faces",
                    "multiview_turn_refit": "multiview / turn refit",
                    "multiview_texture_flow": "multiview / tracked face texture",
                    "multiview_blur_fit": "multiview / exposure pattern fit",
                    "window_face_multiview": "five-frame multiview check",
                    "short_gap_stereo_reread": "multiview / tag reread",
                    "redetected": "re-detected", "pattern_redetected": "pattern re-detected",
                    "flow_recovered": "flow recovered", "patch_flow": "patch flow",
                    "interpolated": "interpolated / no image measurement"}
    state = "ESTIMATED" if estimated else ("LOST" if status == "lost" else "TRACKING")
    source_text = source_names.get(source, source)
    ids = row["source_tag_ids"].replace(";", ",") or "none"
    cv2.rectangle(image, (0, 0), (image.shape[1], 88), (12, 12, 12), -1)
    lines = [f'{camera.id} / {STREAMS[camera.id]} | frame {row["frame"]} | {float(row["time_s"]):.3f}s',
             f"GLOBAL: {state} | {source_text}",
             f'image IDs: {ids} | views: {row["n_views"]} | axes from rigid tag layout']
    for index, text in enumerate(lines):
        cv2.putText(image, text, (10, 23 + index * 27), cv2.FONT_HERSHEY_SIMPLEX, .55,
                    color if index == 1 else (240, 240, 240), 1, cv2.LINE_AA)
    return image


def load_preview_track(results, trail_seconds):
    report = json.loads((results / "summary.json").read_text())
    summary = (json.loads((Path(report["original_results"]) / "summary.json").read_text())
               if "original_results" in report else report)
    alignment = json.loads((results / "tag_alignment.json").read_text())
    transforms = {int(key): np.array(value) for key, value in alignment["T_reference_tag"].items()}
    with (results / "global_poses.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row.setdefault("pose_source", "lost" if row["status"] == "lost" else "original")
    with np.load(results / "global_poses.npz") as payload:
        settings = report.get("settings", {})
        use_filtered = settings.get("offline_filter") == "centered_quadratic" or settings.get("preview_pose_stream") == "filtered"
        pose_stream = "filtered" if use_filtered else "raw"
        poses = payload[f"T_cam0_global_{pose_stream}"]
        timestamps = payload["timestamp_us"]
        if len(rows) != len(poses) or not np.array_equal(timestamps, [int(row["timestamp_us"]) for row in rows]):
            raise ValueError(f"Pose CSV and NPZ timestamps differ in {results}")
        reference = alignment["reference_tag_id"]
        trail = ReferenceTrail(poses, timestamps, payload["status"], reference, trail_seconds) if trail_seconds else None
    max_sync_us = report.get("settings", {}).get("max_sync_us", summary.get("max_sync_us", 1000))
    validated = {int(k): np.asarray(v) for k, v in alignment.get("validated_T_reference_tag", {}).items()}
    return PreviewTrack(Path(summary["recording"]).resolve(), rows, poses, timestamps, transforms,
                        summary["tagsize_m"], reference, max_sync_us, trail,
                        alignment.get("identity_tag_id"), alignment.get("identity_confirmed", False), pose_stream,
                        validated or None)


def draw_grippers_frame(image, camera, tracks, index):
    row = tracks["left"].rows[index]
    lines = [(f'{camera.id} / {STREAMS[camera.id]} | frame {row["frame"]} | {float(row["time_s"]):.3f}s',
              (240, 240, 240))]
    for side, track in tracks.items():
        color = GRIPPER_COLORS[side]
        row = track.rows[index]
        status = row["status"]
        if track.trail is not None:
            track.trail.draw(image, camera, index, visual_color=color, show_legend=False)
        draw_projected_tags(image, camera, status, track.poses[index], track.frame_transforms(index),
                            track.tagsize, color, f"{side[0].upper()} ")
        state = {"measured": "TRACKING", "flow_only": "FLOW", "lost": "LOST", "interpolated": "ESTIMATED"}[status]
        state = {"calibrated_face_multiview": "MULTIVIEW", "recording_face_multiview": "MULTIVIEW",
                 "bidirectional_face_multiview": "MULTIVIEW",
                 "rigid_face_multiview": "MULTIVIEW", "anchored_face_multiview": "MULTIVIEW",
                 "face_consensus_multiview": "MULTIVIEW",
                 "multiview_turn_refit": "MULTIVIEW", "multiview_texture_flow": "TEXTURE",
                 "multiview_blur_fit": "BLUR FIT", "direct_window": "DIRECT",
                 "window_face_multiview": "WINDOW",
                 "short_gap_stereo_reread": "MULTIVIEW"}.get(row["pose_source"], state)
        ids = row["source_tag_ids"].replace(";", ",") or "-"
        identity = "" if track.identity is None else f" ID {track.identity}{'' if track.identity_confirmed else '?'}"
        lines.append((f"{side.upper()}{identity} ref {track.reference} | {state} | IDs {ids}", color))
    cv2.rectangle(image, (0, 0), (image.shape[1], 88), (12, 12, 12), -1)
    for index, (label, color) in enumerate(lines):
        cv2.putText(image, label, (10, 23 + index * 27), cv2.FONT_HERSHEY_SIMPLEX, .55, color, 1, cv2.LINE_AA)
    return image


def render(results, width=960, trail_seconds=0., output=None, *, dual_grippers=False, max_sync_us=None):
    results = Path(results)
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg with libx264 is required to export H.264 previews")
    inputs = {side: results / side for side in GRIPPER_COLORS} if dual_grippers else {"": results}
    tracks = {side: load_preview_track(directory, trail_seconds) for side, directory in inputs.items()}
    primary = next(iter(tracks.values()))
    recording, rows, reference_times = primary.recording, primary.rows, primary.timestamps
    if dual_grippers and any(track.recording != recording or not np.array_equal(track.timestamps, reference_times)
                             for track in tracks.values()):
        raise ValueError("Left and right gripper poses must share the same recording and timestamps")
    if max_sync_us is None:
        max_sync_us = primary.max_sync_us
        if any(track.max_sync_us != max_sync_us for track in tracks.values()):
            raise ValueError("Gripper results have different synchronization thresholds; supply --max-sync-us")
    metadata, cameras, timestamps = load_recording(recording)
    if not np.array_equal(reference_times, timestamps["cam_0"][:len(rows)]):
        raise ValueError("Pose and recording timestamps differ")
    output = results if output is None else Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for side, track in tracks.items():
        if track.trail is not None:
            (output / side).mkdir(exist_ok=True)
            track.trail.export(output / side / "reference_trail.csv")
    settings = {
        "results": str(results.resolve()),
        "trail_seconds": trail_seconds, "trail_coordinate_frame": "cam_0", "trail_pose": (primary.pose_stream if all(
            track.pose_stream == primary.pose_stream for track in tracks.values()) else "per_gripper"),
        "estimated_trail_color": "orange", "max_sync_us": max_sync_us,
    }
    if dual_grippers:
        settings["grippers"] = {side: {"reference_tag_id": track.reference, "outline_bgr": GRIPPER_COLORS[side],
                                      "pose_stream": track.pose_stream}
                                 for side, track in tracks.items()}
    else:
        settings.update(reference_tag_id=primary.reference, visual_trail_color="cyan")
    (output / "render_settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    fps = 1e6 / float(np.median(np.diff(timestamps["cam_0"]))) if len(timestamps["cam_0"]) > 1 else 30.
    height = round(width * cameras["cam_0"].height / cameras["cam_0"].width / 2) * 2
    previews = output / "camera_previews"
    previews.mkdir(exist_ok=True)
    samples = {0, len(rows) - 1} | {index for track in tracks.values() for index, row in enumerate(track.rows)
                                   if row["status"] == "interpolated"}
    for camera_id, stream in STREAMS.items():
        indices = matched_frame_indices(reference_times, timestamps[camera_id], max_sync_us)
        capture = cv2.VideoCapture(str(recording / metadata["files"][f"video_{stream}"]))
        try:
            with h264_writer(previews / f"{camera_id}.mp4", width, height, fps) as sink:
                for index, image in enumerate(read_matched_frames(capture, indices, camera_id)):
                    if image is None:
                        sink.write(missing_camera_frame(width, height, camera_id).tobytes())
                        continue
                    image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
                    if dual_grippers:
                        image = draw_grippers_frame(image, cameras[camera_id], tracks, index)
                    else:
                        if primary.trail is not None:
                            primary.trail.draw(image, cameras[camera_id], index)
                        image = draw_recovered_frame(image, cameras[camera_id], rows[index], primary.poses[index],
                                                     primary.frame_transforms(index), primary.tagsize)
                    sink.write(image.tobytes())
        finally:
            capture.release()
        print(f"Rendered {camera_id}: {len(rows)} frames", flush=True)
    captures = {key: cv2.VideoCapture(str(previews / f"{key}.mp4")) for key in STREAMS}
    try:
        with h264_writer(output / "tracking_preview.mp4", width * 2, height * 2, fps) as sink:
            for index in range(len(rows)):
                images = {}
                for key, capture in captures.items():
                    ok, image = capture.read()
                    if not ok:
                        raise RuntimeError(f"Preview ended early: {key}/{index}")
                    images[key] = image
                mosaic = np.vstack((np.hstack((images["cam_0"], images["cam_1"])),
                                    np.hstack((images["cam_3"], images["cam_2"]))))
                sink.write(mosaic.tobytes())
                if index in samples:
                    cv2.imwrite(str(output / f"recovered_frame_{index:04d}.jpg"), mosaic)
    finally:
        for capture in captures.values():
            capture.release()
    print(f"Saved {output / 'tracking_preview.mp4'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Results directory, or parent of left/ and right/ in dual mode")
    parser.add_argument("--dual-grippers", action="store_true", help="Overlay both grippers on one four-camera video")
    parser.add_argument("--trail-seconds", type=float, default=0., help="Reference tag motion trail duration; 0 disables")
    parser.add_argument("--output", type=Path, help="Video output directory; pose results are read from the input")
    parser.add_argument("--max-sync-us", type=int, help="Override the recorded synchronization threshold for preview")
    args = parser.parse_args()
    if not math.isfinite(args.trail_seconds) or args.trail_seconds < 0:
        parser.error("trail-seconds must be a nonnegative finite number")
    if args.max_sync_us is not None and args.max_sync_us < 0:
        parser.error("max-sync-us must be nonnegative")
    render(args.results, trail_seconds=args.trail_seconds, output=args.output,
           dual_grippers=args.dual_grippers, max_sync_us=args.max_sync_us)


if __name__ == "__main__":
    main()

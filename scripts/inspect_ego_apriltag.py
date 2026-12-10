#!/usr/bin/env python3
"""Identify AprilTags in an image and measure their detection edges in EGO-4B recordings."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path

import cv2
import numpy as np

from ego_detector import create_detector
from track_ego_apriltag import STREAMS, load_recording, matched_frame_indices, object_points, read_matched_frames, triangulate


APRILTAG_FAMILIES = ("tag16h5", "tag25h9", "tag36h10", "tag36h11", "tagCircle21h7", "tagCircle49h12",
                     "tagCustom48h12", "tagStandard41h12", "tagStandard52h13")
MIN_MARGIN = 25.
MIN_MEASURED_FRAMES = 3
AXIS_COLORS = {"x": (45, 55, 245), "y": (65, 205, 65)}  # BGR


def edge_lengths(corners):
    return np.linalg.norm(corners - np.roll(corners, -1, axis=0), axis=1)


def image_axes(corners):
    """Map the tag center and positive axes into this particular camera image."""
    square = object_points(2.)[:, :2].astype(np.float32)
    warp = cv2.getPerspectiveTransform(square, corners)
    probes = np.float32([[[0., 0.], [.85, 0.], [0., .85]]])
    center, x_tip, y_tip = cv2.perspectiveTransform(probes, warp)[0]
    axes = {"origin_px": center.tolist()}
    for name, tip in (("x", x_tip), ("y", y_tip)):
        dx, dy = tip - center
        axes[f"{name}_tip_px"] = tip.tolist()
        axes[f"{name}_deg_cw"] = float(np.degrees(np.arctan2(float(dy), float(dx))) % 360)
    return axes


def same_image_region(a, b):
    overlap, _ = cv2.intersectConvexConvex(a, b)
    return overlap >= .65 * min(cv2.contourArea(a), cv2.contourArea(b))


def image_tags(image, detectors):
    """Keep physical instances separate and retain competing decodes of each region."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    regions = []
    for family, detector in detectors.items():
        for detection in detector.detect(gray):
            corners = np.asarray(detection["lb-rb-rt-lt"], dtype=np.float32)
            if (not np.isfinite(detection["margin"]) or detection["margin"] < MIN_MARGIN
                    or not np.isfinite(corners).all() or cv2.contourArea(corners) <= 0):
                continue
            match = dict(family=family, id=int(detection["id"]), hamming=int(detection["hamming"]),
                         margin=float(detection["margin"]), corners=corners)
            overlapping = [group for group in regions if any(same_image_region(corners, row["corners"]) for row in group)]
            merged = [match]
            for group in overlapping:
                regions.remove(group)
                merged.extend(group)
            regions.append(merged)

    confirmed, ambiguous = [], []
    for region in regions:
        minimum_hamming = min(row["hamming"] for row in region)
        candidates = {}
        for row in sorted(region, key=lambda item: -item["margin"]):
            if row["hamming"] == minimum_hamming:
                candidates.setdefault((row["family"], row["id"]), row)
        entries = list(candidates.values())
        if len(entries) == 1:
            row = entries[0]
            if row["hamming"] == 0:
                row["image_axes"] = image_axes(row["corners"])
            confirmed.append(row)
        else:
            ambiguous.append(entries)
    return confirmed, ambiguous


def image_entry(row):
    return {**row, "corners": row["corners"].tolist(), "edges_px": edge_lengths(row["corners"]).tolist(),
            "identification_status": "decoded" if row["hamming"] == 0 else "candidate"}


def tag_preview(image, confirmed, ambiguous):
    image = image.copy()
    pending = (0, 180, 255)
    labels = [(row, f"{row['family']} ID {row['id']}" + ("?" if row["hamming"] else ""),
               pending if row["hamming"] else (70, 225, 70)) for row in confirmed]
    labels.extend((group[0], "Ambiguous", pending) for group in ambiguous)
    for row, label, color in labels:
        corners = np.rint(row["corners"]).astype(np.int32)
        cv2.polylines(image, [corners], True, color, 2, cv2.LINE_AA)
        for x, y in corners:
            cv2.circle(image, (x, y), 3, color, -1, cv2.LINE_AA)
        axes = row.get("image_axes")
        if axes:
            origin = tuple(np.rint(axes["origin_px"]).astype(int))
            for name, axis_color in AXIS_COLORS.items():
                tip = tuple(np.rint(axes[f"{name}_tip_px"]).astype(int))
                for thickness, stroke in ((4, (25, 25, 25)), (2, axis_color)):
                    cv2.arrowedLine(image, origin, tip, stroke, thickness, cv2.LINE_AA, tipLength=.3)
        x, y = corners.min(axis=0)
        (label_width, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .48, 1)
        origin = (max(0, min(x, image.shape[1] - label_width - 2)), max(15, y - 6))
        cv2.putText(image, label, origin, cv2.FONT_HERSHEY_SIMPLEX, .48, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(image, label, origin, cv2.FONT_HERSHEY_SIMPLEX, .48, color, 1, cv2.LINE_AA)
    if any("image_axes" in row for row in confirmed):
        for x, name in ((7, "x"), (48, "y")):
            origin = (x, image.shape[0] - 8)
            for thickness, stroke in ((4, (25, 25, 25)), (2, AXIS_COLORS[name])):
                cv2.putText(image, "+" + name.upper(), origin, cv2.FONT_HERSHEY_SIMPLEX, .65, stroke,
                            thickness, cv2.LINE_AA)
    return image


def measure_detection_edge(observations, cameras, max_reprojection):
    """Recover metric scale from the camera baseline and check the square geometry."""
    for count in range(len(observations), 1, -1):
        fits = []
        for views in combinations(observations, count):
            try:
                corners = triangulate(views, cameras)
            except (ValueError, np.linalg.LinAlgError):
                continue
            edges = edge_lengths(corners)
            size = float(np.median(edges))
            if not np.isfinite(size) or size <= 0 or np.max(np.abs(edges / size - 1)) > .15:
                continue
            diagonals = np.linalg.norm(corners[:2] - corners[2:], axis=1)
            if np.max(np.abs(diagonals / (np.sqrt(2) * size) - 1)) > .15:
                continue
            rays = np.array([corners.mean(axis=0) - cameras[row["camera"]].center for row in views])
            ray_lengths = np.linalg.norm(rays, axis=1, keepdims=True)
            if np.any(ray_lengths <= 1e-9):
                continue
            rays /= ray_lengths
            if np.min(rays @ rays.T) > np.cos(np.deg2rad(2)):
                continue
            rms = []
            for row in views:
                camera = cameras[row["camera"]]
                pixels = camera.project(corners @ camera.R.T + camera.t)
                rms.append(float(np.sqrt(np.mean(np.square(pixels - row["corners"])))))
            if np.isfinite(rms).all() and max(rms) <= max_reprojection:
                fits.append((max(rms), size))
        if fits:
            return min(fits)[1]
    return None


def summarize_recording_tags(frames, cameras, max_reprojection):
    detected_frames, exact_frames, duplicate_frames = Counter(), Counter(), Counter()
    measurements = defaultdict(list)
    for rows in frames:
        groups = defaultdict(list)
        for row in rows:
            groups[row["family"], row["id"]].append(row)
        for key, observations in groups.items():
            detected_frames[key] += 1
            trusted = [row for row in observations if row["hamming"] == 0]
            if trusted:
                exact_frames[key] += 1
            if len({row["camera"] for row in observations}) < len(observations):
                duplicate_frames[key] += 1
                continue
            size = measure_detection_edge(trusted, cameras, max_reprojection)
            if size is not None:
                measurements[key].append(size)

    results = []
    for family, tag_id in sorted(detected_frames):
        key = family, tag_id
        identified = bool(measurements[key]) or exact_frames[key] >= 2
        record = dict(family=family, id=tag_id, detected_frames=detected_frames[key],
                      zero_hamming_frames=exact_frames[key], duplicate_frames=duplicate_frames[key],
                      identification_status="confirmed" if identified else "candidate",
                      measurement_frames=len(measurements[key]),
                      measurement_status="insufficient_samples", tagsize_m=None)
        if duplicate_frames[key]:
            record["measurement_status"] = "duplicate_id"
        elif measurements[key]:
            low, middle, high = np.percentile(measurements[key], [10, 50, 90])
            record.update(edge_mm=float(middle * 1000), edge_p10_mm=float(low * 1000), edge_p90_mm=float(high * 1000))
            if len(measurements[key]) >= MIN_MEASURED_FRAMES:
                if high - low <= .20 * middle:
                    record.update(measurement_status="measured", tagsize_m=float(middle))
                else:
                    record["measurement_status"] = "inconsistent_size"
        results.append(record)
    return results


def inspect_recording(source, detectors, max_frames, max_sync_us, max_reprojection):
    metadata, cameras, timestamps = load_recording(source)
    count = len(timestamps["cam_0"])
    if not count:
        raise ValueError("cam_0 没有可用时间戳")
    sampled = np.linspace(0, count - 1, min(count, max_frames), dtype=int)
    reference_times = timestamps["cam_0"][sampled]
    frames = [[] for _ in sampled]
    conflicts = []
    preview, preview_view, best_preview_score = None, None, ()
    for camera_id, stream in STREAMS.items():
        path = source / metadata["files"][f"video_{stream}"]
        indices = matched_frame_indices(reference_times, timestamps[camera_id], max_sync_us)
        camera = cameras[camera_id]
        capture = cv2.VideoCapture(str(path))
        try:
            if not capture.isOpened():
                raise ValueError(f"无法读取 {camera_id} 视频 {path}")
            for slot, image in enumerate(read_matched_frames(capture, indices, camera_id)):
                if image is None:
                    continue
                height, width = image.shape[:2]
                if (width, height) != (camera.width, camera.height):
                    raise ValueError(f"{camera_id} 视频分辨率 {width}x{height} 与标定 "
                                     f"{camera.width}x{camera.height} 不一致")
                confirmed, ambiguous = image_tags(image, detectors)
                frames[slot].extend({**row, "camera": camera_id} for row in confirmed)
                conflicts.extend({"camera": camera_id, "frame": int(sampled[slot]),
                                  "candidates": [image_entry(row) for row in group]} for group in ambiguous)
                score = (sum("image_axes" in row for row in confirmed), len(confirmed) + len(ambiguous),
                         sum(row["margin"] for row in confirmed))
                if score > best_preview_score:
                    preview = (image, confirmed, ambiguous)
                    preview_view = {"camera": camera_id, "camera_frame": int(indices[slot]),
                                    "cam0_frame": int(sampled[slot]), "tags": [image_entry(row) for row in confirmed]}
                    best_preview_score = score
        finally:
            capture.release()
    tags = summarize_recording_tags(frames, cameras, max_reprojection)
    return {"mode": "recording", "scanned_frames": len(sampled), "tags": tags,
            "ambiguous": conflicts, "preview_view": preview_view}, preview


def print_summary(report):
    status_text = {"insufficient_samples": "有效多目样本不足", "duplicate_id": "同一画面存在重复 ID",
                   "inconsistent_size": "多帧边长不一致"}
    if not report["tags"] and not report["ambiguous"]:
        print("未识别到 AprilTag。")
    for tag in sorted(report["tags"], key=lambda row: row["identification_status"] == "candidate"):
        label = f"{tag['family']} · ID {tag['id']}"
        if tag["identification_status"] == "candidate":
            label = f"待复核候选 · {label}"
        if report["mode"] == "image":
            pixels = " / ".join(f"{value:.1f}" for value in tag["edges_px"])
            print(f"{label} · 四边 {pixels} px · Hamming {tag['hamming']} · 毫米边长需要已知尺度")
        elif tag["tagsize_m"] is not None:
            print(f"{label} · 检测边长 {tag['edge_mm']:.2f} mm · --tagsize {tag['tagsize_m']:.6g} · "
                  f"{tag['measurement_frames']} 帧 · P10–P90 {tag['edge_p10_mm']:.2f}–{tag['edge_p90_mm']:.2f} mm")
        else:
            print(f"{label} · {status_text[tag['measurement_status']]} · 有效多目 {tag['measurement_frames']} 帧")
    for conflict in report["ambiguous"]:
        labels = ", ".join(f"{row['family']} ID {row['id']}" for row in conflict["candidates"])
        location = f"第 {conflict['frame']} 帧 {conflict['camera']} · " if "camera" in conflict else ""
        print(f"{location}家族或 ID 有歧义 · {labels}")
    view = report.get("preview_view")
    view_tags = view["tags"] if view else report["tags"]
    if any("image_axes" in row for row in view_tags):
        location = f"{view['camera']} 第 {view['camera_frame']} 帧" if view else "照片"
        print(f"{location}中的标签轴方向（画面向右为 0°，顺时针为正，红 +X、绿 +Y）")
        directions = ("右", "右下", "下", "左下", "左", "左上", "上", "右上")
        for row in view_tags:
            if "image_axes" in row:
                parts = []
                for name in AXIS_COLORS:
                    angle = row["image_axes"][f"{name}_deg_cw"]
                    direction = directions[int((angle + 22.5) // 45) % 8]
                    parts.append(f"+{name.upper()} {direction} {round(angle) % 360}°")
                x, y = row["image_axes"]["origin_px"]
                print(f"{row['family']} · ID {row['id']} · 中心 ({x:.0f}, {y:.0f}) px · " + " · ".join(parts))


def main(argv=None):
    parser = argparse.ArgumentParser(description="识别 AprilTag 家族和 ID，并从 EGO-4B 多目录像测量实际检测边长。")
    parser.add_argument("source", type=Path, help="单张图片、EGOViewer 录制目录或带标定的 Taccap MCAP")
    parser.add_argument("--families", nargs="+", choices=APRILTAG_FAMILIES, default=APRILTAG_FAMILIES,
                        help="限定候选家族，默认检查所有 9 个 AprilTag 家族")
    parser.add_argument("--max-frames", type=int, default=24, help="录像均匀抽取的帧数，默认 24")
    parser.add_argument("--max-sync-us", type=int, default=1000, help="相机匹配的最大时间差，单位微秒")
    parser.add_argument("--max-reprojection", type=float, default=2.5, help="测长时的重投影 RMS 门限，单位像素")
    parser.add_argument("--output", type=Path, help="可选的标注图和 JSON 输出目录")
    args = parser.parse_args(argv)
    source = args.source.resolve()
    if not source.exists():
        parser.error(f"找不到输入 {source}")
    if args.max_frames < 1 or args.max_sync_us < 0:
        parser.error("--max-frames 必须为正数，--max-sync-us 必须为非负数")
    if not np.isfinite(args.max_reprojection) or args.max_reprojection <= 0:
        parser.error("--max-reprojection 必须为正的有限数值")
    if args.output is not None and source in (args.output.resolve(), (args.output / "preview.jpg").resolve(),
                                               (args.output / "summary.json").resolve()):
        parser.error("--output 必须与输入文件或录制目录分开")

    try:
        detectors = {family: create_detector(family) for family in dict.fromkeys(args.families)}
        if source.is_dir() or source.suffix.lower() == ".mcap":
            report, preview = inspect_recording(source, detectors, args.max_frames, args.max_sync_us, args.max_reprojection)
        else:
            image = cv2.imread(str(source), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"无法读取图片 {source}")
            tags, conflicts = image_tags(image, detectors)
            report = {"mode": "image", "tags": [image_entry(row) for row in tags],
                      "ambiguous": [{"candidates": [image_entry(row) for row in group]} for group in conflicts]}
            preview = (image, tags, conflicts)
        report.update(source=str(source), families_checked=list(detectors))
        print_summary(report)
        if args.output is not None:
            args.output.mkdir(parents=True, exist_ok=True)
            if preview is not None and not cv2.imwrite(str(args.output / "preview.jpg"), tag_preview(*preview)):
                raise OSError(f"无法保存标注图到 {args.output}")
            (args.output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    except (ImportError, KeyError, OSError, ValueError, RuntimeError, cv2.error) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()

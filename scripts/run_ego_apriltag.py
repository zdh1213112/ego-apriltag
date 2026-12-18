#!/usr/bin/env python3
"""Run EGO multi-tag tracking, gap recovery and the final preview in one command."""

import argparse
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading

from ego_grippers import RIGHT_POSITION_IDS, add_gripper_options, add_tagsize_options, parse_gripper_groups, parse_tagsizes

ROOT = Path(__file__).resolve().parents[1]


def show_progress(log_path, stopped):
    """Forward frame progress while keeping detailed reports in the log."""
    pattern = re.compile(r"^(CUDA detector:|cam_\d \d+/\d+|pose \d+/\d+|Solving |Selecting rigid |"
                         r"Associating shared |ID \d+:|Re-detected |Re-decoded |Rendered |Saved )")
    with log_path.open(errors="replace") as stream:
        while True:
            for line in stream:
                if pattern.match(line):
                    print(line.rstrip(), flush=True)
            if stopped.wait(.2):
                for line in stream:
                    if pattern.match(line):
                        print(line.rstrip(), flush=True)
                return


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="一条命令完成多码跟踪、码间标定、丢帧恢复和预览视频。")
    parser.add_argument("recording", type=Path, help="EGOViewer 录制目录或带内嵌标定的 Taccap .mcap 文件")
    add_tagsize_options(parser)
    parser.add_argument("--reference", type=int, help="参考标签 ID；未指定时使用 --tag-ids 的第一个 ID")
    tags = parser.add_mutually_exclusive_group(required=True)
    tags.add_argument("--tag-ids", type=int, nargs="+", help="单刚体标签 ID，例如 0 1 2 3")
    add_gripper_options(parser, tags)
    parser.add_argument("--family", required=True, help="明确指定标签家族，例如 tag36h11")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                        help="全图检测后端；cuda 加速检测，光流与位姿拟合仍在 CPU 上执行")
    parser.add_argument("--output", type=Path, help="结果目录，默认自动保存到 outputs/")
    parser.add_argument("--max-frames", type=int, default=0, help="试跑帧数，默认 0 处理全部")
    parser.add_argument("--reuse-detections", action="store_true", help="复用相同录制和检测设置的已有角点缓存")
    parser.add_argument("--trail-seconds", type=float, default=0., help="参考 ID 的轨迹拖影时长，单位秒；0 关闭")
    parser.add_argument("--flow-max-frames", type=int, default=15, help="未解码时最多续跟多少帧；0 关闭主跟踪光流")
    parser.add_argument("--cutoff", type=float, default=4., help="自适应滤波最低截止频率，单位 Hz")
    parser.add_argument("--no-filter", action="store_true", help="跳过位姿滤波，仍导出原始位姿")
    parser.add_argument("--max-reprojection", type=float, default=2.5, help="主跟踪和恢复的重投影误差门限，单位像素")
    parser.add_argument("--max-sync-us", type=int, default=1000, help="相机间最大匹配时间差，单位微秒")
    parser.add_argument("--alignment-max-translation", type=float, default=.01, help="码间位置一致性门限，单位米")
    parser.add_argument("--alignment-max-rotation", type=float, default=10., help="码间朝向一致性门限，单位度")
    parser.add_argument("--recovery", choices=("on", "off"), default="on",
                        help="开启离线恢复。32 mm、左右 ID 分开的 tag36h11 专属码双爪会自动启用拖影恢复、五帧复核和短缺口插值")
    parser.add_argument("--patch-recovery", action="store_true", help="从缺口附近已解码的标签启动局部图像块跟踪")
    parser.add_argument("--pattern-recovery", action="store_true", help="在鱼眼原图中重新读取 tag36h11 码格，至少两路相机验证")
    parser.add_argument("--motion-recovery", action="store_true", help="从缺口两端的已解码标签双向跟踪运动，逐相机复核")
    parser.add_argument("--precision-recovery", action="store_true",
                        help="启用双向运动恢复，仍丢失时从实测位姿跟踪码面，并逐相机、逐标签复核")
    parser.add_argument("--exposure-recovery", action="store_true",
                        help="长曝光时分别验证参考码位置和多码旋转，自动启用精度恢复与原图解码")
    parser.add_argument("--blur-recovery", action="store_true",
                        help="在常规恢复后使用多目拖影码面匹配补缺，适用于 tag36h11 且左右 ID 互不重叠")
    parser.add_argument("--direct-window", action=argparse.BooleanOptionalAction,
                        help="仅对残留断轨联合拟合四目码面、曝光拖影和多帧运动。32 mm、左右 ID 分开的 tag36h11 专属码双爪开启恢复时默认启用")
    parser.add_argument("--adaptive-flow", action="store_true",
                        help="实验选项，对仍缺失的位姿使用更宽松的四目光流复核阈值")
    interpolation = parser.add_mutually_exclusive_group()
    interpolation.add_argument("--max-gap-frames", type=int, default=3, help="恢复阶段最多插值补多少帧；0 不插值")
    interpolation.add_argument("--no-interpolation", action="store_true", help="等同 --max-gap-frames 0")
    args = parser.parse_args(argv)
    args.grippers = parse_gripper_groups(parser, args)
    args.tagsizes = parse_tagsizes(parser, args)
    args.refine_trajectory = (args.recovery == "on" and args.shared_gripper_tags and args.family == "tag36h11"
                              and all(size == .032 for size in args.tagsizes.values())
                              and set(args.grippers["left"]).isdisjoint(args.grippers["right"]))
    if args.direct_window and not args.refine_trajectory:
        parser.error("--direct-window 需要 32 mm、左右 ID 不重叠的 tag36h11 专属码双爪并开启恢复")
    # Keep the documented output path stable and separate explicit comparison runs.
    direct_suffix = ""
    if args.direct_window is None:
        args.direct_window = args.refine_trajectory
    elif args.refine_trajectory:
        direct_suffix = "_direct" if args.direct_window else "_no_direct"
    if args.adaptive_flow and not args.refine_trajectory:
        parser.error("--adaptive-flow 需要 32 mm 双爪 tag36h11 默认恢复流程")
    args.precision_recovery |= args.exposure_recovery
    args.pattern_recovery |= args.exposure_recovery
    args.motion_recovery |= args.precision_recovery
    if args.blur_recovery and (args.recovery == "off" or args.family != "tag36h11" or not args.shared_gripper_tags
                               or not set(args.grippers["left"]).isdisjoint(args.grippers["right"])):
        parser.error("--blur-recovery 需要开启恢复，使用 tag36h11 和左右 ID 互不重叠的专属码双爪配置")
    if args.motion_recovery and (not args.shared_gripper_tags or args.recovery == "off" or
                                 not set(args.grippers["left"]).isdisjoint(args.grippers["right"])):
        parser.error("--motion-recovery 需要开启恢复并使用左右 ID 互不重叠的专属码双爪配置")
    if args.patch_recovery and args.recovery == "off":
        parser.error("--patch-recovery 需要 --recovery on")
    if args.pattern_recovery and (args.family != "tag36h11" or args.recovery == "off"):
        parser.error("--pattern-recovery 需要 --family tag36h11 和 --recovery on")
    if args.shared_gripper_tags and args.patch_recovery:
        parser.error("专属码双爪模式不支持 --patch-recovery")
    if (args.shared_gripper_tags and args.pattern_recovery
            and not set(args.grippers["left"]).isdisjoint(args.grippers["right"])):
        parser.error("双爪码格恢复要求左右两组 ID 互不重叠")
    if args.device == "cuda":
        from ego_detector import CUDA_FAMILIES

        if args.family not in CUDA_FAMILIES:
            parser.error(f"CUDA 支持的家族为 {', '.join(CUDA_FAMILIES)}；其他家族使用 --device cpu")
    if not math.isfinite(args.trail_seconds) or args.trail_seconds < 0:
        parser.error("--trail-seconds 必须是非负有限秒数")
    if min(args.max_frames, args.flow_max_frames, args.max_sync_us, args.max_gap_frames) < 0:
        parser.error("帧数和同步时间差不能为负数")
    if any(not math.isfinite(value) or value <= 0 for value in (
            args.cutoff, args.max_reprojection, args.alignment_max_translation, args.alignment_max_rotation)):
        parser.error("滤波频率和误差门限必须是有限正数")
    if args.no_interpolation:
        args.max_gap_frames = 0
    if args.grippers:
        if args.reference is not None:
            parser.error("双夹爪模式请使用 --left-reference 和 --right-reference")
        left, right = args.tagsizes["left"], args.tagsizes["right"]
        left_ref, right_ref = args.grippers["left"][0], args.grippers["right"][0]
        if left == right:
            output_suffix = f"{left * 1000:g}mm_left{left_ref}_right{right_ref}"
        else:
            output_suffix = f"left{left_ref}_{left * 1000:g}mm_right{right_ref}_{right * 1000:g}mm"
        if args.shared_gripper_tags:
            output_suffix += f"_shared{max(args.grippers['left'])}_{max(args.grippers['right'])}"
            if RIGHT_POSITION_IDS.issubset(args.grippers["right"]):
                output_suffix += "_right345"
    else:
        if len(args.tag_ids) < 2 or len(set(args.tag_ids)) != len(args.tag_ids) or min(args.tag_ids) < 0:
            parser.error("--tag-ids 需要至少两个不同的非负 ID；单码请使用 track_ego_apriltag.py")
        args.reference = args.tag_ids[0] if args.reference is None else args.reference
        if args.reference not in args.tag_ids:
            parser.error("参考 ID 必须在跟踪的标签中")
        args.tag_ids = [args.reference] + [tag_id for tag_id in args.tag_ids if tag_id != args.reference]
        output_suffix = f"{args.tagsize * 1000:g}mm_ref{args.reference}"
    args.recording = args.recording.resolve()
    standalone = args.recording.is_file() and args.recording.suffix.lower() == ".mcap"
    if not standalone and (not args.recording.is_dir() or len(list(args.recording.glob("meta_*.json"))) != 1):
        parser.error("请传入包含一个 meta_*.json 的原始录制目录，或带内嵌标定的 Taccap .mcap 文件")
    recording_name = args.recording.stem if standalone else args.recording.name
    args.output = (args.output or ROOT / "outputs" / (
        f"{recording_name}_{output_suffix}"
        + ("_cuda" if args.device == "cuda" else "")
        + ("_adaptive" if args.adaptive_flow else "")
        + direct_suffix
        + ("_patch" if args.patch_recovery else "")
        + ("_pattern" if args.pattern_recovery else "")
        + ("_motion" if args.motion_recovery else "")
        + ("_exposure" if args.exposure_recovery else "_precision" if args.precision_recovery else "")
        + ("_blur" if args.blur_recovery else "")
        + ("_validated_layout" if args.validated_layout else "")
        + ("_refined_layout" if args.refine_layout else "")
        + ("_no_filter" if args.no_filter else ""))).resolve()
    if args.output == args.recording or args.output.is_file():
        parser.error("结果目录必须与原始录制目录分开，且不能是文件")
    if args.refine_trajectory:
        args.pattern_recovery = args.motion_recovery = args.precision_recovery = True
        args.exposure_recovery = args.blur_recovery = True
    if (args.recovery == "on" or args.grippers) and not shutil.which("ffmpeg"):
        parser.error("生成预览需要 FFmpeg，请先完成 README 中的安装步骤")
    return args


def main(argv=None):
    args = parse_args(argv)
    output = args.output
    recovery_enabled = args.recovery == "on"
    tracking = output / "tracking" if recovery_enabled else output
    groups = tuple(args.grippers) if args.grippers else ("",)
    tag_options = ([option for name, ids in args.grippers.items()
                    for option in (f"--{name}-tag-ids", *map(str, ids))]
                   if args.grippers else ["--tag-ids", *map(str, args.tag_ids)])
    size_options = (["--tagsize", str(args.tagsize)] if args.tagsize is not None else
                    ["--left-tagsize", str(args.left_tagsize), "--right-tagsize", str(args.right_tagsize)])
    track_command = [
        "track_ego_apriltag.py", str(args.recording), "--family", args.family, "--device", args.device,
        *tag_options, *size_options,
        *(["--shared-gripper-tags"] if args.shared_gripper_tags else []),
        *(["--refine-layout"] if args.refine_layout else []),
        *(["--validated-layout", *args.validated_layout] if args.validated_layout else []),
        "--max-frames", str(args.max_frames), "--flow-max-frames", str(args.flow_max_frames),
        "--cutoff", str(args.cutoff), "--max-reprojection", str(args.max_reprojection),
        "--max-sync-us", str(args.max_sync_us),
        "--alignment-max-translation", str(args.alignment_max_translation),
        "--alignment-max-rotation", str(args.alignment_max_rotation),
        "--trail-seconds", str(args.trail_seconds), "--output", str(tracking)]
    if recovery_enabled or args.grippers:
        track_command.append("--no-video")
    if args.reuse_detections:
        track_command.append("--reuse-detections")
    if args.no_filter:
        track_command.append("--no-filter")
    commands = [("跟踪标签并计算码间外参", track_command)]
    if recovery_enabled:
        for name in groups:
            prefix = {"left": "左爪", "right": "右爪", "": ""}[name]
            commands.append((prefix + "恢复短暂丢帧", [
                "recover_ego_apriltag.py", str(tracking / name), "--output", str(output / name),
                "--max-gap-frames", str(args.max_gap_frames), "--cutoff", str(args.cutoff),
                "--device", args.device,
                *(["--no-filter"] if args.no_filter else []),
                *(["--patch-recovery"] if args.patch_recovery else []),
                *(["--pattern-recovery"] if args.pattern_recovery else []),
                *(["--motion-recovery"] if args.motion_recovery else []),
                *(["--precision-recovery"] if args.precision_recovery else []),
                *(["--exposure-recovery"] if args.exposure_recovery else []),
                *(["--blur-recovery"] if args.blur_recovery else []),
                *(["--adaptive-flow"] if args.adaptive_flow else []),
                *(["--direct-window"] if args.direct_window else []),
                *(["--refine-trajectory"] if args.refine_trajectory else []),
                "--max-sync-us", str(args.max_sync_us),
                "--max-reprojection", str(args.max_reprojection)]))
    if recovery_enabled or args.grippers:
        commands.append(("生成双爪预览视频" if args.grippers else "生成预览视频",
                         ["render_ego_recovery.py", "--trail-seconds", str(args.trail_seconds),
                          *(["--dual-grippers", "--max-sync-us", str(args.max_sync_us)] if args.grippers else []),
                          str(output)]))
    output.mkdir(parents=True, exist_ok=True)
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    (output / "run_settings.json").write_text(json.dumps(settings, ensure_ascii=False, indent=2) + "\n")
    log_path = output / "processing.log"
    stopped = threading.Event()
    progress = None
    try:
        with log_path.open("w") as log:
            backend = "CPU（AprilTag / OpenCV / SciPy）"
            if args.device == "cuda":
                backend = ("CUDA 全图检测；CPU 码字解码、共用码关联与 KB 位姿拟合" if args.shared_gripper_tags
                           else "CUDA 全图检测；CPU 码字解码、局部重检、光流与 KB 位姿拟合")
            print(f"计算后端：{backend}", flush=True)
            progress = threading.Thread(target=show_progress, args=(log_path, stopped), daemon=True)
            progress.start()
            for index, (label, command) in enumerate(commands, 1):
                print(f"{index}/{len(commands)} {label}…", flush=True)
                log.write(f"\n{index}/{len(commands)} {label}\n")
                log.flush()
                subprocess.run([sys.executable, str(ROOT / "scripts" / command[0]), *command[1:]],
                               check=True, stdout=log, stderr=subprocess.STDOUT)
    except subprocess.CalledProcessError:
        detail = "\n".join(log_path.read_text(errors="replace").splitlines()[-8:])
        raise SystemExit(f"{label}未完成。\n{detail}\n详细日志：{log_path}") from None
    finally:
        stopped.set()
        if progress is not None:
            progress.join()
    for name in groups:
        if name:
            print("左爪" if name == "left" else "右爪")
        print_result(output / name, recovery_enabled, show_video=not args.grippers)
    if args.grippers:
        print(f"双爪视频：{output / 'tracking_preview.mp4'}")


def print_result(output, recovery_enabled, show_video=True):
    summary = json.loads((output / "summary.json").read_text())
    alignment = json.loads((output / "tag_alignment.json").read_text())
    visual = summary["image_supported_frames"] if recovery_enabled else summary["valid_frames"]
    interpolated = summary["interpolated_frames"] if recovery_enabled else 0
    lost = summary["remaining_lost_frames"] if recovery_enabled else summary["lost_frames"]
    print(f"完成：视觉有效 {visual}/{summary['frames']} 帧，插值 {interpolated} 帧，丢失 {lost} 帧。")
    movement = summary.get("after_first_measurement")
    if movement and movement["first_frame"] is not None:
        print(f"从首次测量帧 {movement['first_frame']} 起，丢失 {movement['lost_frames']} 帧，"
              f"最长连续缺口 {movement['longest_gap_frames']} 帧。")
    if summary.get("settings", {}).get("refine_trajectory"):
        geometry = "匹配的设备微调标定" if summary["window_geometry"] == "matched_profile" else "录像自带标定"
        texture = summary.get("texture_tracks", {})
        rotations = sum(row["orientation_only"] or row.get("corrected_existing", False) for row in texture.values())
        recovered = len(summary["visual_anchors"]) + len(texture) - rotations
        print(f"多目复核使用{geometry}，恢复 {recovered} 个图像位姿，"
              f"复核修正 {rotations} 个单码旋转和 {len(summary.get('turn_refits', {}))} 个跳变，"
              f"最终插值 {len(summary['interpolation_brackets'])} 帧。")
    if "direct_windows" in summary:
        print(f"曝光窗口直接法额外恢复 {len(summary['direct_windows'])} 个图像位姿。")
    if "identity_tag_id" in alignment:
        identity = alignment["identity_tag_id"]
        print(f"专属码 ID {identity} {'已确认' if alignment['identity_confirmed'] else '未确认'}。")
    if alignment.get("reference_available") is False:
        print(f"参考码 ID {alignment['reference_tag_id']} 未能定位或标定，整段位姿为 lost。")
    if alignment.get("unaligned_tag_ids"):
        print(f"未能标定的标签：{alignment['unaligned_tag_ids']}，未参与统一位姿。")
    if show_video:
        print(f"视频：{output / 'tracking_preview.mp4'}")
    print(f"外参：{output / 'tag_alignment.json'}")
    print(f"位姿：{output / 'global_poses.csv'}")


if __name__ == "__main__":
    main()

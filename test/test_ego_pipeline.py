"""Checks for the single-command user workflow and failure propagation."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_ego_apriltag import main, parse_args


class PipelineTests(unittest.TestCase):
    def test_documented_32mm_command_runs_verified_recovery_for_each_gripper(self):
        with TemporaryDirectory() as directory:
            recording = Path(directory) / "test.mcap"
            recording.touch()
            args = [str(recording), "--family", "tag36h11", "--shared-gripper-tags",
                    "--left-tag-ids", "0", "1", "2", "7", "--right-tag-ids", "3", "4", "5", "8",
                    "--left-reference", "2", "--right-reference", "3", "--tagsize", ".032",
                    "--output", str(Path(directory) / "out")]
            with patch("run_ego_apriltag.subprocess.run") as run, patch("run_ego_apriltag.print_result"), redirect_stdout(io.StringIO()):
                main([*args, "--max-gap-frames", "3"])
            calls = [call.args[0] for call in run.call_args_list]
            self.assertEqual([Path(c[1]).name for c in calls], ["track_ego_apriltag.py", "recover_ego_apriltag.py",
                                                               "recover_ego_apriltag.py", "render_ego_recovery.py"])
            for cmd in calls[1:3]:
                self.assertTrue({"--blur-recovery", "--exposure-recovery", "--refine-trajectory",
                                 "--direct-window"} <= set(cmd))
                self.assertEqual(cmd[cmd.index("--max-gap-frames")+1], "3")
            self.assertIn("--dual-grippers", calls[-1])
            settings = Path(directory) / "out" / "run_settings.json"
            self.assertTrue(json.loads(settings.read_text())["direct_window"])
            with patch("run_ego_apriltag.subprocess.run") as direct, patch("run_ego_apriltag.print_result"), redirect_stdout(io.StringIO()):
                main([*args, "--no-direct-window"])
            for call in direct.call_args_list[1:3]:
                self.assertNotIn("--direct-window", call.args[0])
                self.assertIn("--refine-trajectory", call.args[0])
            self.assertFalse(json.loads(settings.read_text())["direct_window"])
            auto = args[:-2]
            self.assertEqual(parse_args(auto).output.name, "test_32mm_left2_right3_shared7_8_right345")
            self.assertNotIn("--refine-layout", calls[0])
            self.assertTrue(parse_args([*auto, "--refine-layout"]).output.name.endswith("_refined_layout"))
            with patch("run_ego_apriltag.subprocess.run") as trial, patch("run_ego_apriltag.print_result"), redirect_stdout(io.StringIO()):
                main([*args, "--refine-layout"])
            self.assertIn("--refine-layout", trial.call_args_list[0].args[0])
            self.assertTrue(parse_args([*auto, "--direct-window"]).direct_window)
            self.assertTrue(parse_args([*auto, "--no-direct-window"]).output.name.endswith("_no_direct"))
            visual_only = parse_args([*args, "--no-interpolation"])
            self.assertTrue(visual_only.refine_trajectory)
            self.assertTrue(visual_only.direct_window)
            self.assertEqual(visual_only.max_gap_frames, 0)
            other_size = args.copy()
            other_size[other_size.index("--tagsize")+1] = ".030"
            legacy = args.copy()
            legacy[legacy.index("--right-tag-ids")+1:legacy.index("--right-tag-ids")+5] = ["0","1","2","8"]
            legacy[legacy.index("--right-reference")+1] = "0"
            for unsupported in (legacy, other_size, [*args, "--recovery", "off"]):
                parsed = parse_args(unsupported)
                self.assertFalse(parsed.refine_trajectory)
                self.assertFalse(parsed.direct_window)
                with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                    parse_args([*unsupported, "--direct-window"])

    def test_dual_grippers_share_detection_and_recover_separately(self):
        with TemporaryDirectory() as temporary:
            recording = Path(temporary) / "recording"
            recording.mkdir()
            (recording / "meta_test.json").write_text("{}")
            output = Path(temporary) / "results"
            calls = []

            def run(command, **kwargs):
                calls.append(command[1:])
                if Path(command[1]).name == "recover_ego_apriltag.py":
                    side = Path(command[2]).name
                    destination = output / side
                    destination.mkdir()
                    (destination / "summary.json").write_text(json.dumps({
                        "frames": 10, "image_supported_frames": 10,
                        "interpolated_frames": 0, "remaining_lost_frames": 0}))
                    (destination / "tag_alignment.json").write_text("{}")

            common = [str(recording), "--family", "tag36h11", "--output", str(output)]
            left = ["--left-tag-ids", "0", "1", "2", "3"]
            right = ["--right-tag-ids", "4", "5", "6", "7"]
            references = ["--left-reference", "1", "--right-reference", "6"]
            sizes = ["--left-tagsize", "0.03", "--right-tagsize", "0.02"]
            with patch("run_ego_apriltag.shutil.which", return_value="/usr/bin/ffmpeg"), \
                    patch("run_ego_apriltag.subprocess.run", side_effect=run), redirect_stdout(io.StringIO()):
                main([*common, *left, *right, *sizes, *references])
            self.assertEqual(len(calls), 4)
            self.assertEqual(Path(calls[0][0]).name, "track_ego_apriltag.py")
            start = calls[0].index("--left-tag-ids")
            self.assertEqual(calls[0][start:start + len(left + right)],
                             ["--left-tag-ids", "1", "0", "2", "3", "--right-tag-ids", "6", "4", "5", "7"])
            start = calls[0].index("--left-tagsize")
            self.assertEqual(calls[0][start:start + len(sizes)], sizes)
            self.assertNotIn("--tagsize", calls[0])
            settings = json.loads((output / "run_settings.json").read_text())
            self.assertEqual(settings["tagsizes"], {"left": .030, "right": .020})
            self.assertEqual((settings["left_reference"], settings["right_reference"]), (1, 6))
            for index, side in ((1, "left"), (2, "right")):
                self.assertEqual(Path(calls[index][0]).name, "recover_ego_apriltag.py")
                self.assertEqual(calls[index][1:4], [str(output / "tracking" / side), "--output", str(output / side)])
            self.assertEqual(Path(calls[3][0]).name, "render_ego_recovery.py")
            self.assertIn("--dual-grippers", calls[3])
            self.assertEqual(calls[3][-1], str(output))
            for invalid in (left, [*left, "--right-tag-ids", "0", "5"],
                            [*left, *right, "--reference", "0"], [*left, *right, "--left-reference", "6"],
                            ["--tag-ids", "0", "1", "--right-reference", "1"]):
                with self.subTest(invalid=invalid), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    parse_args([*common, "--tagsize", ".020", *invalid])

    def test_dual_default_output_distinguishes_different_tag_sizes(self):
        with TemporaryDirectory() as temporary:
            recording = Path(temporary) / "recording"
            recording.mkdir()
            (recording / "meta_test.json").write_text("{}")
            common = [str(recording), "--family", "tag36h11", "--recovery", "off",
                      "--left-tag-ids", "0", "1", "--right-tag-ids", "4", "5"]
            equal = parse_args([*common, "--tagsize", ".020"])
            different = parse_args([*common, "--left-tagsize", ".030", "--right-tagsize", ".020"])
            self.assertEqual(equal.output.name, "recording_20mm_left0_right4")
            self.assertEqual(different.output.name, "recording_left0_30mm_right4_20mm")

    def test_anchored_gripper_pattern_recovery_requires_disjoint_position_ids(self):
        with TemporaryDirectory() as temporary:
            (Path(temporary) / "meta_test.json").write_text("{}")
            common = [temporary, "--family", "tag36h11", "--tagsize", ".032", "--shared-gripper-tags",
                      "--pattern-recovery", "--left-tag-ids", "0", "1", "2", "7", "--right-tag-ids"]
            self.assertTrue(parse_args(common + ["3", "4", "5", "8"]).pattern_recovery)
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(common + ["0", "1", "2", "8"])

    def test_cuda_default_output_preserves_cpu_results(self):
        with TemporaryDirectory() as temporary:
            recording = Path(temporary) / "recording"
            recording.mkdir()
            (recording / "meta_test.json").write_text("{}")
            common = [str(recording), "--family", "tag36h11", "--tag-ids", "0", "1", "2", "3",
                      "--tagsize", ".020", "--reference", "0", "--recovery", "off"]
            cpu = parse_args([*common, "--device", "cpu"])
            cuda = parse_args([*common, "--device", "cuda"])
            self.assertEqual(cuda.output.name, cpu.output.name + "_cuda")
            self.assertNotEqual(cpu.output, cuda.output)
            patch_flow = parse_args([*common, "--device", "cuda", "--recovery", "on", "--patch-recovery"])
            self.assertEqual(patch_flow.output.name, cuda.output.name + "_patch")
            patterns = parse_args([*common, "--device", "cuda", "--recovery", "on", "--patch-recovery", "--pattern-recovery"])
            self.assertEqual(patterns.output.name, patch_flow.output.name + "_pattern")
            unfiltered = parse_args([*common, "--device", "cuda", "--no-filter"])
            self.assertEqual(unfiltered.output.name, cuda.output.name + "_no_filter")

    def test_complete_workflow_preserves_reference_paths_and_interpolation_choice(self):
        for visual_only in (False, True):
            with self.subTest(visual_only=visual_only), TemporaryDirectory() as temporary:
                recording = Path(temporary) / "recording with spaces"
                recording.mkdir()
                (recording / "meta_test.json").write_text("{}")
                output = Path(temporary) / "results with spaces"
                calls = []

                def run(command, **kwargs):
                    calls.append(command)
                    script = Path(command[1]).name
                    if script == "recover_ego_apriltag.py":
                        (output / "summary.json").write_text(json.dumps({
                            "frames": 10, "image_supported_frames": 8,
                            "interpolated_frames": 0 if visual_only else 1,
                            "remaining_lost_frames": 2 if visual_only else 1}))
                        (output / "tag_alignment.json").write_text(json.dumps({"unaligned_tag_ids": []}))
                    elif script == "render_ego_recovery.py":
                        self.assertTrue((output / "summary.json").exists())
                        (output / "tracking_preview.mp4").touch()
                    self.assertTrue(kwargs["check"])
                    self.assertEqual(kwargs["stderr"], subprocess.STDOUT)

                args = [str(recording), "--family", "tag36h11", "--tag-ids", "0", "1", "2", "3",
                        "--tagsize", ".020", "--reference", "1", "--output", str(output),
                        "--flow-max-frames", "7", "--cutoff", "2", "--max-reprojection", "1.25",
                        "--max-sync-us", "250", "--alignment-max-translation", ".005",
                        "--alignment-max-rotation", "5", "--recovery", "on", "--trail-seconds", "1.5"]
                args.extend(["--device", "cuda" if visual_only else "cpu"])
                if visual_only:
                    args.extend(["--no-interpolation", "--reuse-detections", "--patch-recovery",
                                 "--pattern-recovery", "--no-filter"])
                else:
                    args.extend(["--max-gap-frames", "3"])
                console = io.StringIO()
                with patch("run_ego_apriltag.shutil.which", return_value="/usr/bin/ffmpeg"), \
                        patch("run_ego_apriltag.subprocess.run", side_effect=run), redirect_stdout(console):
                    main(args)
                self.assertEqual([Path(command[1]).name for command in calls], [
                    "track_ego_apriltag.py", "recover_ego_apriltag.py", "render_ego_recovery.py"])
                start = calls[0].index("--tag-ids") + 1
                self.assertEqual(calls[0][start:start + 4], ["1", "0", "2", "3"])
                self.assertEqual(calls[0][calls[0].index("--family") + 1], "tag36h11")
                for command in calls[:2]:
                    self.assertEqual(command[command.index("--device") + 1], "cuda" if visual_only else "cpu")
                self.assertEqual(calls[0][calls[0].index("--output") + 1], str(output / "tracking"))
                self.assertEqual(float(calls[0][calls[0].index("--trail-seconds") + 1]), 1.5)
                self.assertIn("--no-video", calls[0])
                self.assertEqual("--reuse-detections" in calls[0], visual_only)
                self.assertEqual("--patch-recovery" in calls[1], visual_only)
                for command in calls[:2]:
                    self.assertEqual("--no-filter" in command, visual_only)
                self.assertEqual("--pattern-recovery" in calls[1], visual_only)
                if visual_only:
                    self.assertEqual(calls[1][calls[1].index("--max-sync-us") + 1], "250")
                for flag, value in (("--flow-max-frames", 7), ("--cutoff", 2), ("--max-reprojection", 1.25),
                                    ("--max-sync-us", 250), ("--alignment-max-translation", .005),
                                    ("--alignment-max-rotation", 5)):
                    self.assertEqual(float(calls[0][calls[0].index(flag) + 1]), value)
                self.assertEqual(calls[1][calls[1].index("--max-gap-frames") + 1], "0" if visual_only else "3")
                self.assertEqual(float(calls[1][calls[1].index("--cutoff") + 1]), 2)
                self.assertEqual(float(calls[1][calls[1].index("--max-reprojection") + 1]), 1.25)
                self.assertEqual(float(calls[2][calls[2].index("--trail-seconds") + 1]), 1.5)
                self.assertEqual(calls[2][-1], str(output))
                self.assertTrue((output / "tracking_preview.mp4").exists())
                self.assertIn(str(output / "tracking_preview.mp4"), console.getvalue())
                settings = json.loads((output / "run_settings.json").read_text())
                self.assertEqual(settings["flow_max_frames"], 7)
                self.assertEqual(settings["max_gap_frames"], 0 if visual_only else 3)
                self.assertEqual(settings["trail_seconds"], 1.5)
                self.assertEqual(settings["no_filter"], visual_only)

    def test_recovery_can_be_disabled_without_losing_the_preview(self):
        with TemporaryDirectory() as temporary:
            recording = Path(temporary) / "recording"
            recording.mkdir()
            (recording / "meta_test.json").write_text("{}")
            output = Path(temporary) / "results"

            def run(command, **kwargs):
                self.assertEqual(Path(command[1]).name, "track_ego_apriltag.py")
                self.assertEqual(command[command.index("--output") + 1], str(output))
                self.assertNotIn("--no-video", command)
                self.assertEqual(float(command[command.index("--trail-seconds") + 1]), 1.5)
                (output / "summary.json").write_text(json.dumps({"frames": 10, "valid_frames": 9, "lost_frames": 1}))
                (output / "tag_alignment.json").write_text(json.dumps({"unaligned_tag_ids": []}))
                (output / "tracking_preview.mp4").touch()

            console = io.StringIO()
            with patch("run_ego_apriltag.shutil.which", return_value=None), \
                    patch("run_ego_apriltag.subprocess.run", side_effect=run) as execute, redirect_stdout(console):
                main([str(recording), "--family", "tag36h11", "--tag-ids", "0", "1", "2", "3",
                      "--tagsize", ".020", "--output", str(output), "--recovery", "off", "--max-gap-frames", "0",
                      "--trail-seconds", "1.5"])
            self.assertEqual(execute.call_count, 1)
            self.assertIn("1/1", console.getvalue())
            self.assertIn("视觉有效 9/10 帧，插值 0 帧，丢失 1 帧", console.getvalue())
            self.assertTrue((output / "tracking_preview.mp4").exists())

    def test_failed_tracking_stops_recovery_and_rendering(self):
        with TemporaryDirectory() as temporary:
            recording = Path(temporary) / "recording"
            recording.mkdir()
            (recording / "meta_test.json").write_text("{}")
            output = Path(temporary) / "results"
            with patch("run_ego_apriltag.shutil.which", return_value="/usr/bin/ffmpeg"), \
                    patch("run_ego_apriltag.subprocess.run", side_effect=subprocess.CalledProcessError(1, "tracking")) as run, \
                    redirect_stdout(io.StringIO()), \
                    self.assertRaisesRegex(SystemExit, "跟踪标签并计算码间外参未完成"):
                main([str(recording), "--family", "tag36h11", "--tag-ids", "0", "1", "2", "3",
                      "--tagsize", ".020", "--output", str(output)])
            self.assertEqual(run.call_count, 1)
            self.assertFalse((output / "tracking_preview.mp4").exists())

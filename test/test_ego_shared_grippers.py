"""Offline association with repeated IDs and independently moving bodies."""

from contextlib import redirect_stderr
import io
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ego_shared_grippers import assign_shared, associate_grippers
from recover_ego_apriltag import fill_short_pose_gaps
from track_ego_apriltag import Camera, fit_pose, object_points, parse_args, project_pose


class SharedGripperTests(unittest.TestCase):
    def test_overlap_requires_explicit_mode_and_private_id_parity(self):
        common = ["recording", "--tagsize", ".030", "--left-tag-ids", "0", "1", "2", "3",
                  "--right-tag-ids", "0", "1", "2"]
        with redirect_stderr(io.StringIO()):
            for options in (["4"], ["5", "--shared-gripper-tags"], ["2", "--shared-gripper-tags"]):
                with self.subTest(options=options), self.assertRaises(SystemExit):
                    parse_args(common + options)
        args = parse_args(common + ["4", "--shared-gripper-tags", "--left-reference", "2", "--right-reference", "2"])
        self.assertEqual(args.grippers, {"left": [2, 0, 1, 3], "right": [2, 0, 1, 4]})

    def fixture(self, sizes, include_right_identity=True, speed=.011, include_right_shared=True):
        K = np.array([[550., 0., 320.], [0., 550., 200.], [0., 0., 1.]])
        cameras = {f"cam_{i}": Camera(f"cam_{i}", K, np.zeros(4), np.eye(3), np.array([-.065 * i, 0., 0.]))
                   for i in range(3)}
        times = 1_000_000 + np.arange(30) * 16667
        frames = {tag: [[] for _ in times] for tag in range(5)}
        means = {}
        groups = {"left": [2, 0, 1, 3], "right": [2, 0, 1, 4]}
        offsets = np.array([[0., 0., 0.], [.060, 0., 0.], [0., .060, 0.], [.060, .060, 0.]])
        for side, tags in groups.items():
            left = side == "left"
            size = sizes[side]
            means[side] = []
            for i in range(len(times)):
                center = np.array([(-1 if left else 1) * (.155 - i * speed),
                                   -.12 if left else .06, .6])
                means[side].append(center + offsets[2])
                for tag in tags:
                    if tag >= 3 and (i not in range(4, 12) and i not in range(22, 26)
                                     or not left and not include_right_identity):
                        continue
                    if tag < 3 and not left and not include_right_shared:
                        continue
                    plane = object_points(size) + offsets[min(tag, 3)]
                    for camera in cameras.values():
                        frames[tag][i].append({"camera": camera.id, "frame": i, "timestamp_us": int(times[i]),
                                               "source": "decoded", "tag_id": tag, "hamming": 0,
                                               "corners": project_pose(camera, np.eye(3), center, plane).tolist()})
        args = SimpleNamespace(tagsizes=sizes, cutoff=None, max_reprojection=2.5,
                               alignment_max_translation=.01, alignment_max_rotation=10.)
        return groups, frames, cameras, times, means, args

    def test_offline_tracks_reused_ids_before_between_and_after_identity_anchors(self):
        for sizes in ({"left": .024, "right": .030}, {"left": .030, "right": .030}):
            with self.subTest(sizes=sizes):
                groups, frames, cameras, times, means, args = self.fixture(sizes)
                sides = associate_grippers(frames, groups, cameras, times, args)
                for side, (selected, alignment, report, rows) in sides.items():
                    self.assertEqual(alignment["reference_tag_id"], 2)
                    self.assertEqual(alignment["identity_tag_id"], groups[side][-1])
                    self.assertEqual(set(map(int, alignment["T_reference_tag"])), set(groups[side]))
                    self.assertEqual(report["identity_observed_frames"], 12)
                    self.assertEqual(report["ambiguous_frames"], [])
                    self.assertTrue(all(r["status"] == "measured" for r in rows))
                    np.testing.assert_allclose([r["t"] for r in rows], means[side], atol=.0005)
                for tag in (0, 1, 2):
                    for a, b in zip(sides["left"][0][tag], sides["right"][0][tag]):
                        self.assertTrue(set(map(id, a)).isdisjoint(map(id, b)))

    def test_never_invents_the_right_gripper_from_shared_ids(self):
        sizes = {"left": .024, "right": .030}
        groups, frames, cameras, times, _, args = self.fixture(sizes, include_right_identity=False)
        sides = associate_grippers(frames, groups, cameras, times, args)
        _, alignment, report, rows = sides["right"]
        self.assertFalse(alignment["identity_confirmed"])
        self.assertEqual(report["identity_observed_frames"], 0)
        self.assertTrue(all(r["status"] == "lost" for r in rows))
        self.assertTrue(all(r["status"] == "measured" for r in sides["left"][3]))

    def test_rechecks_flipped_single_view_anchor_before_filtering(self):
        spike = 8

        def flip_anchor(observations, *args, **kwargs):
            pose = fit_pose(observations, *args, **kwargs)
            if pose is not None and any(row["tag_id"] == 4 and row["frame"] == spike for row in observations):
                pose["R"] = Rotation.from_rotvec([0., 0., 2.6]).as_matrix() @ pose["R"]
            return pose

        for shared_visible in (True, False):
            with self.subTest(shared_visible=shared_visible):
                sizes = {"left": .024, "right": .030}
                groups, frames, cameras, times, means, args = self.fixture(sizes)
                frames[4][spike] = frames[4][spike][:1]
                if not shared_visible:
                    for tag in (0, 1, 2):
                        frames[tag][spike] = frames[tag][spike][:len(cameras)]
                with patch("ego_shared_grippers.fit_pose", side_effect=flip_anchor):
                    sides = associate_grippers(frames, groups, cameras, times, args)
                selected, _, report, rows = sides["right"]
                if shared_visible:
                    self.assertEqual(report["monocular_refit_frames"], [spike])
                    self.assertEqual(report["monocular_rejected_frames"], [])
                    self.assertEqual(rows[spike]["status"], "measured")
                    self.assertIn(4, rows[spike]["source_tag_ids"])
                    self.assertEqual(rows[spike]["n_views"], 3)
                    np.testing.assert_allclose(rows[spike]["t"], means["right"][spike], atol=.0005)
                    np.testing.assert_allclose(rows[spike]["R"], np.eye(3), atol=.001)
                    for tag in (0, 1, 2):
                        self.assertTrue(set(map(id, selected[tag][spike])).isdisjoint(
                            map(id, sides["left"][0][tag][spike])))
                else:
                    self.assertEqual(report["monocular_refit_frames"], [])
                    self.assertEqual(report["monocular_rejected_frames"], [spike])
                    self.assertEqual(rows[spike]["status"], "lost")

    def test_no_shared_calibration_when_two_static_layouts_fit_equally_well(self):
        for visible in (True, False):
            with self.subTest(include_right_shared=visible):
                groups, frames, cameras, times, _, args = self.fixture(
                    {"left": .030, "right": .030}, speed=0., include_right_shared=visible)
                for _, alignment, _, rows in associate_grippers(frames, groups, cameras, times, args).values():
                    self.assertTrue(alignment["identity_confirmed"])
                    self.assertFalse(alignment["reference_available"])
                    self.assertTrue(all(row["status"] == "lost" for row in rows))

    def test_equal_image_claims_are_ambiguous_and_block_interpolation(self):
        K = np.array([[550., 0., 320.], [0., 550., 200.], [0., 0., 1.]])
        cam = Camera("cam_0", K, np.zeros(4), np.eye(3), np.zeros(3))
        pose = np.eye(4)
        pose[2, 3] = .6
        points = object_points(.03)
        row = {"camera": cam.id, "tag_id": 0, "corners": project_pose(cam, np.eye(3), pose[:3, 3], points)}
        picks, conflicts = assign_shared([row], {"left": pose, "right": pose},
                                         {"left": {0: points}, "right": {0: points}},
                                         {"left": 5., "right": 5.}, {cam.id: cam})
        self.assertEqual(picks, {"left": [], "right": []})
        self.assertEqual(conflicts, {"left", "right"})
        valid = {"status": "measured", "R": np.eye(3), "t": pose[:3, 3]}
        rows = [dict(valid, time_s=0.), {"status": "lost", "time_s": .02}, dict(valid, time_s=.04)]
        self.assertEqual(fill_short_pose_gaps(rows)[1]["status"], "interpolated")
        self.assertEqual(fill_short_pose_gaps(rows, excluded_frames=[1])[1]["status"], "lost")


if __name__ == "__main__":
    unittest.main()

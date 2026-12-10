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
from ego_shared_grippers import (
    anchored_poses, assign_shared, associate_grippers, calibrate_from_anchors, metric_tag_poses,
    recheck_side_specific_poses,
)
from recover_ego_apriltag import fill_short_pose_gaps
from track_ego_apriltag import Camera, fit_pose, matrix, monocular_candidates, object_points, parse_args, project_pose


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

    def fixture(self, sizes, include_right_identity=True, speed=.011, include_right_shared=True, groups=None):
        K = np.array([[550., 0., 320.], [0., 550., 200.], [0., 0., 1.]])
        cameras = {f"cam_{i}": Camera(f"cam_{i}", K, np.zeros(4), np.eye(3), np.array([-.065 * i, 0., 0.]))
                   for i in range(3)}
        times = 1_000_000 + np.arange(30) * 16667
        groups = groups or {"left": [2, 0, 1, 3], "right": [2, 0, 1, 4]}
        frames = {tag: [[] for _ in times] for tags in groups.values() for tag in tags}
        means = {}
        offsets = np.array([[0., 0., 0.], [.060, 0., 0.], [0., .060, 0.], [.060, .060, 0.]])
        for side, tags in groups.items():
            left = side == "left"
            size = sizes[side]
            tag_offsets = dict(zip(sorted(tags), offsets))
            means[side] = []
            for i in range(len(times)):
                center = np.array([(-1 if left else 1) * (.155 - i * speed),
                                   -.12 if left else .06, .6])
                means[side].append(center + tag_offsets[tags[0]])
                for tag in tags:
                    if tag == max(tags) and (i not in range(4, 12) and i not in range(22, 26)
                                             or not left and not include_right_identity):
                        continue
                    if tag != max(tags) and not left and not include_right_shared:
                        continue
                    plane = object_points(size) + tag_offsets[tag]
                    for camera in cameras.values():
                        frames[tag][i].append({"camera": camera.id, "frame": i, "timestamp_us": int(times[i]),
                                               "source": "decoded", "tag_id": tag, "hamming": 0,
                                               "corners": project_pose(camera, np.eye(3), center, plane).tolist()})
        args = SimpleNamespace(tagsizes=sizes, cutoff=None, max_reprojection=2.5,
                               alignment_max_translation=.01, alignment_max_rotation=10.)
        return groups, frames, cameras, times, means, args

    def test_side_specific_position_ids_track_after_private_tags_leave_view(self):
        options = ["recording", "--tagsize", ".032", "--shared-gripper-tags", "--left-reference", "2",
                   "--right-reference", "3", "--left-tag-ids", "7", "0", "1", "2", "--right-tag-ids"]
        for bad in (["3", "4", "6", "8"], ["3", "4", "5", "2"], ["3", "4", "5", "9"]):
            with self.subTest(ids=bad), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(options + bad)
        parsed = parse_args(options + ["8", "3", "4", "5"])
        groups, frames, cameras, times, means, args = self.fixture(parsed.tagsizes, groups=parsed.grippers)
        sides = associate_grippers(frames, groups, cameras, times, args)
        for side, identity, positions in (("left", 7, [0, 1, 2]), ("right", 8, [3, 4, 5])):
            _, alignment, _, rows = sides[side]
            self.assertEqual(alignment["identity_tag_id"], identity)
            self.assertEqual(alignment["shared_tag_ids"], positions)
            self.assertEqual(alignment["reference_tag_id"], 2 if side == "left" else 3)
            self.assertEqual(rows[-1]["source_tag_ids"], positions)
            np.testing.assert_allclose([row["t"] for row in rows], means[side], atol=.0005)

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

    def test_same_frame_camera_pairs_do_not_veto_a_unique_multiview_tag(self):
        groups = {"left": [2, 0, 1, 7], "right": [3, 4, 5, 8]}
        _, frames, cameras, _, _, args = self.fixture({"left": .032, "right": .032}, groups=groups)
        anchors = anchored_poses(frames[8], cameras, .032, args.max_reprojection)

        def split_pairs(*params):
            R, t = metric_tag_poses(*params)[0]
            return [(R, t), (R, t + [.018, 0, 0])]

        with patch("ego_shared_grippers.metric_tag_poses", side_effect=split_pairs):
            inputs = (anchors, frames[3], cameras, .032, args)
            self.assertIsNone(calibrate_from_anchors(*inputs))
            fit, method, support = calibrate_from_anchors(*inputs, side_specific=True)
            self.assertEqual(method, "multiview_fit")
            self.assertEqual(len(support), 12)
            np.testing.assert_allclose(fit["T"][:3, 3], [-.060, -.060, 0.], atol=.0005)
            frames[3][5].append(frames[3][5][0].copy())
            _, _, support = calibrate_from_anchors(*inputs, side_specific=True)
            self.assertEqual(len(support), 11)
            self.assertNotIn(5, support)
            for i in (4, 6, 7, 8, 9, 10, 11):
                frames[3][i].append(frames[3][i][0].copy())
            self.assertIsNone(calibrate_from_anchors(*inputs, side_specific=True))

    def test_disjoint_refit_uses_image_evidence_for_consecutive_weak_frames(self):
        groups = {"left": [2, 0, 1, 7], "right": [3, 4, 5, 8]}
        _, frames, cams, timestamps, means, _ = self.fixture({"left": .032, "right": .032}, groups=groups)
        offsets = {7: np.eye(4), 2: matrix(np.eye(3), np.array([-.060, 0., 0.]))}
        # The tracker stores the private-tag pose and exports ID 2 as its reference.
        truth = [matrix(np.eye(3), p + [.060, 0., 0.]) for p in means["left"]]
        poses = [dict(R=T[:3, :3], t=T[:3, 3], observations=frames[2][i], source_rms=.5)
                 for i, T in enumerate(truth)]
        original = poses[7]
        for i in (8, 9, 10, 11):
            poses[i] = dict(R=Rotation.from_rotvec([0., 1.7, 0.]).as_matrix(), t=truth[i][:3, 3],
                            observations=frames[7][i][:1], source_rms=.3)
        poses[9] = None
        frames[2][10].append(frames[2][10][0].copy())  # Duplicate instance.
        frames[2][11] = []  # Only the private tag remains.
        report = recheck_side_specific_poses(poses, frames, offsets, 2, cams, .032, timestamps * 1e-6, 2.5)
        self.assertEqual([r["frame"] for r in report["side_specific_refits"]], [8, 9])
        self.assertIs(poses[7], original)
        for i in (8, 9):
            self.assertEqual(len(poses[i]["observations"]), 6)
            np.testing.assert_allclose(matrix(poses[i]["R"], poses[i]["t"]), truth[i], atol=1e-8)
        self.assertEqual(len(poses[10]["observations"]), 1)

    def test_conflicting_second_view_vetoes_boundary_flip_but_cannot_publish_a_pose(self):
        _, _, cams, _, _, _ = self.fixture({"left": .032, "right": .032})
        xyz = object_points(.032)
        R, t = Rotation.from_rotvec([.1, 1., 0.]).as_matrix(), np.array([.03, .02, .35])
        rows = [dict(camera=c.id, tag_id=8, hamming=int(i == 1), source="decoded",
                     corners=project_pose(c, R, t, xyz)) for i, c in enumerate(cams.values())]
        candidates = monocular_candidates(rows[0], cams["cam_0"], xyz)
        wrong_R, wrong_t = max(candidates, key=lambda v: Rotation.from_matrix(R.T @ v[0]).magnitude())
        weak = dict(R=wrong_R, t=wrong_t, observations=rows[:1], source_rms=.3)
        strong = dict(R=R, t=t, observations=rows, source_rms=.6)
        for sightings, adjacent, rejected in ((rows[:2], strong, True), (rows[:1], strong, False),
                                             (rows[:2], None, False)):
            poses = [weak, adjacent]
            report = recheck_side_specific_poses(poses, {8: [sightings, []]}, {8: np.eye(4)}, 8,
                                                 cams, .032, np.array([0., .017]), 2.5)
            self.assertEqual(report["contradicted_monocular_frames"], [0] if rejected else [])
            self.assertEqual(report["side_specific_refits"], [])
            self.assertIs(poses[0], None if rejected else weak)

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

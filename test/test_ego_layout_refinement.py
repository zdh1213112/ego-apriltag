"""Adversarial short-baseline layout calibration and isolation from the tracking path."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ego_layout_refinement import check_layouts, refine_translation
from ego_window_recovery import camera_signature
from track_ego_apriltag import Camera, matrix, object_points, project_pose


class WeakLayoutTests(unittest.TestCase):
    def setUp(self):
        K = np.array([[510., 0., 800.], [0., 510., 600.], [0., 0., 1.]])
        self.rig = {f"cam_{i}": Camera(f"cam_{i}", K, np.zeros(4), np.eye(3), np.array([-x, 0., 0.]))
                    for i, x in enumerate([0., .04, .14, -.07])}
        self.target = matrix(Rotation.from_euler('y', .3).as_matrix(), np.array([.055, .01, .035]))
        self.bad = self.target.copy()
        self.bad[2, 3] -= .012
        self.frames = {7: [], 0: []}
        self.ids = list(range(15))
        for i in self.ids:
            rotation = Rotation.from_rotvec([.04, -.05 + .01*i, .08]).as_matrix()
            t = np.array([.02, .03, .55 + .002*i])
            for tag, offset in [(7, np.eye(4)), (0, self.target)]:
                points = object_points(.032) @ offset[:3, :3].T + offset[:3, 3]
                self.frames[tag].append([
                    dict(camera=key, tag_id=tag, hamming=0, source="decoded",
                         corners=project_pose(cam, rotation, t, points).tolist())
                    for key, cam in self.rig.items() if tag == 7 or key in ("cam_0", "cam_1") or i % 3 == 0])
        self.inputs = (self.ids, self.frames[7], self.frames[0], self.rig, .032, 2.5)

    def test_recovers_depth_leaving_rotation_and_separate_frames_intact(self):
        new, audit = refine_translation(self.bad, *self.inputs)
        self.assertTrue(audit["accepted"])
        self.assertTrue(set(audit["fit_frames"]).isdisjoint(audit["holdout_frames"]))
        np.testing.assert_array_equal(new[:3, :3], self.bad[:3, :3])
        np.testing.assert_allclose(new, self.target, atol=1e-6)

    def test_duplicate_or_corrupt_witnesses_cannot_change_layout(self):
        for i in (0, 6, 12):
            for hit in self.frames[0][i]:
                hit["corners"] = np.array(hit["corners"]) + 8
        result, audit = refine_translation(self.bad, *self.inputs)
        self.assertIs(result, self.bad)
        self.assertEqual(audit["reason"], "holdout_not_improved")
        for i in (0, 6, 12):
            self.frames[0][i].append(self.frames[0][i][0])
        result, audit = refine_translation(self.bad, *self.inputs)
        self.assertIs(result, self.bad)
        self.assertEqual(audit["reason"], "insufficient_holdout")

    def test_large_shift_requires_views_outside_the_pair_consensus(self):
        bad = self.target.copy()
        bad[2, 3] -= .020
        result, audit = refine_translation(bad, *self.inputs)
        self.assertIs(result, bad)
        self.assertEqual(audit["reason"], "large_shift_unconfirmed")
        result, audit = refine_translation(bad, self.ids[4:], *self.inputs[1:])
        self.assertEqual(audit["extra_holdout_frames"], [0, 3])
        self.assertTrue(audit["accepted"])
        np.testing.assert_allclose(result, self.target, atol=1e-6)

    def test_default_reports_only_and_never_moves_reference_or_private_tag(self):
        ref = matrix(np.eye(3), np.array([.02, 0., .03]))
        offsets = {7: np.eye(4), 0: self.bad.copy(), 2: ref.copy()}
        evidence = {tag: dict(method="triangulated", inlier_frames=self.ids) for tag in (0, 2)}
        inputs = ({"left": (7, None, offsets, evidence)}, {"left": [2, 0, 7]}, self.frames,
                  self.rig, "test", {"left": .032}, 2.5)
        self.assertEqual(check_layouts(*inputs, True)["left"]["reason"], "no_matching_profile")
        profile = dict(serial="test", format=1, camera_signature=camera_signature(self.rig),
                       parameters=[0.] * 18)
        with patch("ego_layout_refinement.matching_profile", return_value=profile):
            report = check_layouts(*inputs, False)["left"]
            self.assertFalse(report["applied"])
            self.assertEqual(set(report["T_reference_tag"]), {"0"})
            np.testing.assert_allclose(report["T_reference_tag"]["0"], np.linalg.inv(ref) @ self.target, atol=1e-6)
            np.testing.assert_array_equal(offsets[0], self.bad)
            with patch("ego_layout_refinement.check_tracking_geometry", return_value=False):
                blocked = check_layouts(*inputs, True)["left"]
            self.assertEqual(blocked["checks"]["0"]["reason"], "tracking_geometry_disagrees")
            self.assertFalse(blocked["applied"])
            np.testing.assert_array_equal(offsets[0], self.bad)
            self.assertTrue(check_layouts(*inputs, True)["left"]["applied"])
            np.testing.assert_allclose(offsets[0], self.target, atol=1e-6)
            np.testing.assert_array_equal(offsets[7], np.eye(4))
            np.testing.assert_array_equal(offsets[2], ref)

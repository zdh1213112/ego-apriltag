"""Regression checks for motion-gap measurements, exclusion and filter isolation."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ego_motion_recovery import after_first_measurement, local_corner_offsets, motion_windows, verified_fit
from recover_ego_apriltag import filter_completed
from track_ego_apriltag import Camera, object_points, project_pose


class MotionRecoveryTests(unittest.TestCase):
    def setUp(self):
        K = np.array([[520., 0., 320.], [0., 520., 240.], [0., 0., 1.]])
        self.cameras = {str(i): Camera(str(i), K, np.zeros(4), np.eye(3), np.array(v))
                        for i, v in enumerate(([0., 0., 0.], [-.09, 0., 0.], [0., -.10, 0.]))}
        self.points = {3: object_points(.032)}
        self.alignment = {"reference_tag_id": 3, "T_reference_tag": {"3": np.eye(4)}}
        self.R, self.t = np.eye(3), np.array([.015, -.02, .48])

    def test_only_internal_time_bounded_windows_with_measured_boundaries(self):
        rows = [dict(status=s, time_s=i / 60) for i, s in enumerate(
            ["lost", "measured", "lost", "lost", "measured", "lost", "measured", "lost"])]
        self.assertEqual([r.tolist() for r in motion_windows(rows, {5})], [[2, 3]])
        self.assertEqual(after_first_measurement(rows), {"first_frame": 1, "frames": 7, "lost_frames": 4,
                                                         "longest_gap_frames": 2, "gaps": [[2, 3], [5, 5], [7, 7]]})
        rows[4]["time_s"] = .50
        self.assertEqual(motion_windows(rows, {5}), [])

    def test_known_square_requires_three_independent_views_and_two_consistent_paths(self):
        hits = []
        for name, cam in self.cameras.items():
            q = project_pose(cam, self.R, self.t, self.points[3])
            hits.append(dict(camera=name, tag_id=3, source="forward_flow", corners=q, directions=(q, q),
                             anchors=(100, 112), offsets=(np.zeros_like(q), np.zeros_like(q))))
        verify = lambda rows: verified_fit(rows, self.cameras, self.points, .032, self.alignment, 2.5, .8, True)
        fit, report = verify(hits)
        np.testing.assert_allclose(fit["t"], self.t, atol=1e-7)
        self.assertLess(report["max_held_out_rms_px"], 1e-5)
        self.assertIsNone(verify(hits[:2]))
        self.assertIsNone(verify(hits + hits[:1]))
        moved = []
        for row in hits:
            q = row["corners"]
            moved.append(dict(row, directions=(q - [2., 0.], q + [2., 0.])))
        self.assertIsNone(verify(moved))

    def test_offsets_require_stable_anchors_on_each_side(self):
        camera = self.cameras["0"]
        q = project_pose(camera, self.R, self.t, self.points[3])
        rows = [dict(status="measured", pose_source="original", R=self.R, t=self.t, n_views=3) for i in range(12)]
        windows = (range(3, -1, -1), range(8, 12))
        seen = {i: q + .2 for i in range(12)}
        offsets = local_corner_offsets(seen, windows, rows, camera, self.points[3], 2.5)
        np.testing.assert_allclose(offsets, .2, atol=1e-9)
        for i in range(8, 12):
            seen[i] = q + 1.5
        self.assertIsNone(local_corner_offsets(seen, windows, rows, camera, self.points[3], 2.5))

    def test_recovered_flow_does_not_shift_existing_raw_pattern_or_filtered_pose(self):
        def measured(i, source):
            return dict(status="measured", pose_source=source, R=self.R, t=self.t + [i / 100., 0., 0.], time_s=i/60)
        old = [measured(0, "original"), dict(status="lost"), measured(2, "pattern_redetected"), measured(3, "original")]
        new = [dict(row) for row in old]
        new[1] = dict(measured(1, "bidirectional_tag_flow"), status="flow_only")
        filter_completed(old, 4., preserve_baseline=True)
        filter_completed(new, 4., preserve_baseline=True)
        for i in (0, 2, 3):
            np.testing.assert_array_equal(new[i]["filtered_t"], old[i]["filtered_t"])
            np.testing.assert_array_equal(new[i]["filtered_R"], old[i]["filtered_R"])

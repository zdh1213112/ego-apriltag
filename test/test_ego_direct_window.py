"""Regression checks for direct window recovery of residual gaps."""
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ego_direct_window import SQUARE, advance, project, recover_direct_windows, solve_gap, templates, windows
from ego_pattern_recovery import NATIVE_ORDER
from track_ego_apriltag import Camera, object_points


class DirectWindowTests(unittest.TestCase):
    def setUp(self):
        K = np.array([[520., 0., 160.], [0., 520., 120.], [0., 0., 1.]])
        self.cameras = {str(i): Camera(str(i), K, np.zeros(4), np.eye(3), np.array([x, y, 0.]), 320, 240)
                        for i, (x, y) in enumerate([(.05, 0.), (-.05, 0.), (0., .05), (0., -.05)])}
        self.poses = np.tile(np.eye(4), (4, 1, 1))
        self.poses[:, 2, 3] = .42
        self.poses[:, 0, 3] = [-.012, -.004, .004, .012]
        self.points = {tag: object_points(.032)+[x, 0, 0] for tag, x in [(1, -.026), (2, .026)]}

    def test_projection_jacobian(self):
        cam, points, pose = self.cameras["0"], self.points[2], self.poses[0]
        _, jac = project(cam, pose, points, np.zeros(2))
        for j, d in enumerate(np.eye(6)*.001):
            uv = [project(cam, advance(pose, shift), points, np.zeros(2))[0] for shift in (d, -d)]
            np.testing.assert_allclose(jac[:, :, j], (uv[0]-uv[1])/.002, atol=1.e-5)

    def test_only_bounded_unambiguous_gaps(self):
        stamps = np.arange(4)*33333
        status = np.array(["measured", "lost", "lost", "flow_only"])
        self.assertEqual(len(list(windows(self.poses, stamps, status, set()))), 1)
        self.assertFalse(list(windows(self.poses, stamps, status, {2})))
        self.assertFalse(list(windows(self.poses, stamps+[0, 0, 33000, 33000], status, set())))
        mixed = np.array(["measured", "interpolated", "lost", "flow_only"])
        self.assertFalse(list(windows(self.poses, stamps, mixed, set())))
        for count, period in [(13, 16667), (12, 40000)]:
            poses = np.tile(self.poses[0], (count+2, 1, 1))
            states = np.array(["measured", *(["lost"]*count), "measured"])
            self.assertFalse(list(windows(poses, np.arange(count+2)*period, states, set())))
        for first in ("lost", "interpolated"):
            changed = np.array([first, *status[1:]])
            self.assertFalse(list(windows(self.poses, stamps, changed, set())))

    def test_protected_rows_skip_image_access_and_keep_existing_poses(self):
        times = np.arange(4)*33333
        context = ({}, self.cameras, {"cam_0": times})
        tracking = {"family": "tag36h11", "tagsize_m": .032}
        layout = {"reference_available": True, "identity_confirmed": True}
        for status, blocked in [
                (["measured", "measured", "flow_only", "measured"], set()),
                (["measured", "interpolated", "lost", "measured"], set()),
                (["measured", "lost", "lost", "measured"], {2})]:
            rows = [dict(status=s, timestamp_us=t, filtered_R=p[:3, :3].copy(), filtered_t=p[:3, 3].copy())
                    for s, t, p in zip(status, times, self.poses)]
            self.assertEqual(recover_direct_windows(rows, tracking, layout, context, {1, 2}, blocked, 1000, 2.5), {})
            self.assertEqual([r["status"] for r in rows], status)
            np.testing.assert_array_equal([r["filtered_t"] for r in rows], self.poses[:, :3, 3])
            np.testing.assert_array_equal([r["filtered_R"] for r in rows], self.poses[:, :3, :3])

    def test_moving_pattern_recovers_missing_poses_but_not_blank_images(self):
        bank = templates([1, 2, 3])
        true = self.poses.copy()
        true[1:3, 1, 3] = .003
        frames = []
        for pose in true[1:3]:
            crops = {}
            for key, cam in self.cameras.items():
                image = np.full((240, 320), 255, np.uint8)
                for tag, face in self.points.items():
                    uv = project(cam, pose, face[NATIVE_ORDER], np.zeros(2))[0]
                    warp = cv2.getPerspectiveTransform(SQUARE, np.float32(uv))
                    tile = cv2.warpPerspective(bank[tag, 0], warp, (320, 240), borderValue=255)
                    image = np.minimum(image, tile)
                crops[key] = cv2.blur(image, (5, 1)), np.zeros(2), 16000
            frames.append(crops)
        before = self.poses.copy()
        found = solve_gap(self.poses, frames, self.cameras, self.points, bank, 33333, 2.5)
        self.assertEqual(set(found), {1, 2})
        for i, (pose, audit) in found.items():
            self.assertEqual(audit["n_views"], 4)
            self.assertLess(np.linalg.norm(pose[:3, 3]-true[i, :3, 3]), .001)
        np.testing.assert_array_equal(before, self.poses)
        swapped = {1: self.points[2], 2: self.points[1]}
        self.assertFalse(solve_gap(self.poses, frames, self.cameras, swapped, bank, 33333, 2.5))
        stereo = [{k: f[k] for k in ("0", "1")} for f in frames]
        self.assertFalse(solve_gap(self.poses, stereo, self.cameras, self.points, bank, 33333, 2.5))
        for frame in frames:
            for image, _, _ in frame.values():
                image.fill(127)
        self.assertFalse(solve_gap(self.poses, frames, self.cameras, self.points, bank, 33333, 2.5))


if __name__ == "__main__":
    unittest.main()

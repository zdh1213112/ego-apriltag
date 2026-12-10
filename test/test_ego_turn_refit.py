import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ego_bracket_images import face_points
from ego_turn_refit import turn_candidates, verify_turn
from track_ego_apriltag import Camera, project_pose


class TurnRefitTests(unittest.TestCase):
    def test_true_fast_rotation_and_excluded_anchors_do_not_trigger_review(self):
        times = np.arange(5) * 33000
        poses = np.tile(np.eye(4), (5, 1, 1))
        poses[:, :3, :3] = Rotation.from_euler("y", [0, 9, 18, 27, 36], degrees=True).as_matrix()
        rows = [dict(n_views=3, n_valid_tags=2) for _ in times]
        rows[2] = dict(n_views=1, n_valid_tags=1)
        data = dict(timestamp_us=times, status=np.full(5,"measured"), T_cam0_global_raw=poses,
                    T_cam0_global_filtered=poses)
        self.assertFalse(turn_candidates(rows, data, set()))
        poses[2, :3, :3] = Rotation.from_euler("y", -45, degrees=True).as_matrix()
        self.assertEqual(set(turn_candidates(rows, data, set())), {2})
        self.assertFalse(turn_candidates(rows, data, {1}))
        data["status"][3] = "lost"
        self.assertFalse(turn_candidates(rows, data, set()))

    def test_current_faces_must_independently_predict_omitted_pixels(self):
        intrinsics = np.array([[540.,0.,320.],[0.,540.,240.],[0.,0.,1.]])
        cameras = {name: Camera(name, intrinsics, np.zeros(4), np.eye(3), np.array([x, 0., 0.]))
                   for name,x in (("a", 0.), ("b", -.09))}
        face = np.eye(4)
        face[:3, :3] = Rotation.from_euler("y", 65, degrees=True).as_matrix()
        face[:3, 3] = [.038, 0., .014]
        offsets, points = face_points(dict(T_reference_tag={"3": np.eye(4), "8":face}), .032)
        pose = np.eye(4)
        pose[:3, 3] = [.03, .01, .49]
        old = pose.copy()
        old[:3, :3] = Rotation.from_euler("x", 60, degrees=True).as_matrix()
        hits = [dict(camera=c,tag_id=k,corners=project_pose(cameras[c], pose[:3,:3], pose[:3,3], points[k]))
                for c,k in (("a",3),("b",3),("b",8))]
        def check(observations, native):
            return verify_turn(observations, native, 3, old, [pose, pose], cameras, points, offsets, .032, 2.5)
        fitted, info = check(hits, [hits[0]])
        np.testing.assert_allclose(fitted, pose, atol=1e-8)
        self.assertTrue(info["holdouts"]["camera"] and info["holdouts"]["tag_id"])
        self.assertIsNone(check(hits[:2], [hits[0]]))
        self.assertIsNone(check(hits, []))
        self.assertIsNone(check(hits, [dict(hits[0], corners=hits[0]["corners"] + 5)]))
        self.assertIsNone(check([dict(hits[0], corners=hits[0]["corners"] + 6), *hits[1:]], [hits[0]]))
        old[:3, 3] += [.009, 0., 0.]
        guide = pose.copy()
        guide[:3, 3] = old[:3, 3]
        self.assertIsNone(verify_turn(hits, [hits[0]], 3, old, [guide, pose], cameras,
                                      points, offsets, .032, 2.5))


if __name__ == "__main__":
    unittest.main()

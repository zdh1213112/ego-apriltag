"""Verify camera profile provenance and independent held-out exposure constraints."""
import sys
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from ego_window_recovery import (
    anchored_face_pose, camera_signature, checking_cameras, recover_windows,
    verified_window, verify_bidirectional_faces, verify_face_consensus,
)
from ego_blurred_faces import multitag_seed, verified_pose
from track_ego_apriltag import Camera, object_points, project_pose


class WindowVerificationTests(unittest.TestCase):
    def setUp(self):
        focal = np.array([[520.,0.,320.],[0.,520.,240.],[0.,0.,1.]])
        self.cameras = {f"cam_{i}": Camera(f"cam_{i}",focal.copy(),np.zeros(4),np.eye(3),-np.array(center))
                        for i,center in enumerate(((0.,0.,0.),(.12,0.,0.),(0.,.10,0.),(-.07,0.,0.)))}
        self.points = {2:object_points(.032)}
        self.stamps = np.array([0,33000,66400,100100,134000])
        self.rows = []
        for t in (self.stamps-self.stamps[2])*1.e-6:
            center = np.array([.01+.35*t+.8*t*t,.02,.49])
            self.rows.append([dict(camera=k,tag_id=2,directions=2,core=.98,margin=.8,
                                   corners=project_pose(cam,np.eye(3),center,self.points[2]))
                              for k,cam in self.cameras.items()])

    def solve(self,rows):
        return verified_window(rows,self.stamps,self.cameras,self.points,{2:np.eye(4)},.032,2)

    def test_quadratic_at_actual_center_time(self):
        pose, evidence = self.solve(self.rows)
        np.testing.assert_allclose(pose[:3,3],[.01,.02,.49],atol=1e-7)
        self.assertLess(evidence["holdout_mm"],1e-3)
        self.assertLess(evidence["holdout_px"],1e-3)

    def test_missing_center_or_inconsistent_exposure_is_rejected(self):
        dropped = self.rows.copy()
        dropped[2] = self.rows[2][:2]
        self.assertIsNone(self.solve(dropped))
        displaced = self.rows.copy()
        displaced[2] = [dict(h,corners=h["corners"]+[5.,1.]) for h in self.rows[2]]
        self.assertIsNone(self.solve(displaced))

    def test_invalid_clock_is_rejected(self):
        self.stamps = self.stamps.astype(float)
        self.stamps[1] = np.nan
        self.assertIsNone(self.solve(self.rows))

    def test_close_camera_pair_can_verify_independently_using_nonplanar_faces(self):
        cameras = dict(list(self.cameras.items())[:3])
        cameras["cam_1"] = Camera("cam_1", cameras["cam_0"].K, np.zeros(4), np.eye(3), np.array([-.004,0.,0.]))
        offset = np.eye(4)
        offset[:3,:3] = [[0.,0.,1.],[0.,1.,0.],[-1.,0.,0.]]
        offset[:3,3] = [.03, .01, .02]
        layout = {2: np.eye(4), 7: offset}
        points = {k: self.points[2] @ T[:3,:3].T + T[:3,3] for k,T in layout.items()}
        xyz = np.array([.02, .015, .48])
        hits = [dict(camera=name, tag_id=k, core=.97, margin=.7, directions=2,
                     corners=project_pose(c, np.eye(3), xyz, ps))
                for name,c in cameras.items() for k,ps in points.items()]
        self.assertIsNone(verified_pose(hits, cameras, points, layout, 2, .032))
        pose, audit = verified_pose(hits, cameras, points, layout, 2, .032, allow_multitag_seed=True)
        np.testing.assert_allclose(pose[:3,3], xyz, atol=1.e-7)
        self.assertTrue(audit["multitag_seed_used"])
        self.assertLess(audit["holdout_px"], .001)
        self.assertIsNone(multitag_seed([h for h in hits if h["tag_id"] == 2], cameras, points))
        bad = [dict(h, corners=h["corners"] + [7., 0.]) if h["camera"] == "cam_2" else h for h in hits]
        self.assertIsNone(verified_pose(bad, cameras, points, layout, 2, .032, allow_multitag_seed=True))

    def test_retry_masks_interpolants_and_keeps_visual_anchors(self):
        states = np.array(["measured", "lost", "interpolated", "measured"])
        data = dict(status=states.copy(), T_cam0_global_raw=np.tile(np.eye(4), (4,1,1)), n_views=np.array([3,0,0,3]))
        true_pose = np.eye(4)
        true_pose[0,3] = .35
        evidence = dict(n_views=3)
        def pass_stub(inputs, *args, retry=False):
            if not retry:
                return {1: (true_pose, evidence)}
            self.assertEqual(inputs["status"].tolist(), ["measured", "flow_only", "lost", "measured"])
            np.testing.assert_array_equal(inputs["T_cam0_global_raw"][1], true_pose)
            self.assertTrue(np.isnan(inputs["T_cam0_global_raw"][2]).all())
            self.assertEqual(inputs["n_views"][1], 3)
            return {2: (true_pose, evidence)}
        with patch("ego_window_recovery._window_pass", side_effect=pass_stub):
            result = recover_windows(data, None, {}, Path("."), {}, set(), None, set(), 1000, 2.5)
        self.assertEqual(set(result), {1,2})
        np.testing.assert_array_equal(data["status"], states)
        np.testing.assert_array_equal(data["T_cam0_global_raw"][2], np.eye(4))

    def test_corner_bias_needs_visual_anchors_on_both_sides_and_current_pixels(self):
        offset = np.eye(4)
        offset[:3, 3] = [.04, .01, .006]
        layout = {2: np.eye(4), 7: offset}
        points = {tag: self.points[2] + T[:3, 3] for tag, T in layout.items()}
        center = np.array([.01, .02, .49])
        rows, biases = [], {}
        for name, camera in self.cameras.items():
            for tag, xyz in points.items():
                pixels = project_pose(camera, np.eye(3), center, xyz)
                bias = np.tile([.8, -.5], (4, 1))
                rows.append(dict(camera=name, tag_id=tag, directions=2, core=.95, margin=.7,
                                 corners=pixels+bias, decoded_corners=pixels))
                biases[name, tag] = {1: bias, 3: bias}

        def solve(hits, supports, segments):
            return anchored_face_pose(2, hits, supports, self.stamps, segments,
                                      self.cameras, points, layout, .032, 2, 2.5)

        segment = np.zeros(5, dtype=int)
        pose, audit = solve(rows, biases, segment)
        np.testing.assert_allclose(pose[:3, 3], center, atol=1.e-7)
        self.assertEqual(audit["anchor_frames"], [1, 3])
        self.assertIsNone(solve(rows, biases, np.array([0, 0, 1, 1, 1])))
        inconsistent = {key: {1: spans[1], 3: spans[3]+4} for key, spans in biases.items()}
        self.assertIsNone(solve(rows, inconsistent, segment))
        bad = [dict(rows[0], decoded_corners=rows[0]["decoded_corners"]+5), *rows[1:]]
        self.assertIsNone(solve(bad, biases, segment))

    def test_reference_and_second_face_must_support_bidirectional_solution(self):
        offset = np.eye(4)
        offset[:3, 3] = [.04, .01, .006]
        points = {2: self.points[2], 7: self.points[2] + offset[:3, 3]}
        center = np.array([.01, .02, .49])
        rows = [dict(camera=name, tag_id=tag, directions=2, core=.95, margin=.7,
                     corners=project_pose(cam, np.eye(3), center, xyz))
                for name, cam in self.cameras.items() for tag, xyz in points.items()]
        rows[-1] = dict(rows[-1], directions=1, corners=rows[-1]["corners"] + [1.5, 0.])

        def check(hits):
            return verify_bidirectional_faces(hits, self.cameras, points, {2: np.eye(4), 7: offset}, .032, 2, 2.5)

        pose, audit, support = check(rows)
        np.testing.assert_allclose(pose[:3, 3], center, atol=1.e-7)
        self.assertEqual(len(support), len(rows) - 1)
        self.assertLess(audit["face_split_mm"], 1.e-4)
        self.assertIsNone(check([*rows[:-1], dict(rows[-1], corners=rows[-1]["corners"] + 8)]))
        self.assertIsNone(check([dict(rows[0], decoded_corners=rows[0]["corners"]+5), *rows[1:]]))
        self.assertIsNone(check([dict(rows[0], core=.1, decoded_corners=rows[0]["corners"]+5), *rows[1:]]))
        self.assertIsNone(check([*rows, rows[1]]))
        self.assertIsNone(check([h for h in rows if h["tag_id"] == 7]))

    def test_face_consensus_keeps_native_and_one_way_shape_checks(self):
        offset = np.eye(4)
        offset[:3, 3] = [.04, .01, .006]
        points = {2: self.points[2], 7: self.points[2] + offset[:3, 3]}
        center = np.array([.01, .02, .49])
        rows = [dict(camera=name, tag_id=tag, directions=2, core=.95, margin=.7,
                     corners=project_pose(cam, np.eye(3), center, xyz))
                for name, cam in self.cameras.items() for tag, xyz in points.items()]
        rows[-1] = dict(rows[-1], directions=1, corners=rows[-1]["corners"] + [2., 0.])

        def check(group):
            return verify_face_consensus(group, self.cameras, self.cameras, points,
                                         {2: np.eye(4), 7: offset}, .032, 2, 2.5)

        pose, evidence = check(rows)
        np.testing.assert_allclose(pose[:3, 3], center, atol=1e-7)
        self.assertEqual(evidence["one_way_checks"], 1)
        warped = rows[-1]["corners"] + np.array([[2, 1], [-2, -1], [2, -1], [-2, 1]])
        self.assertIsNone(check([*rows[:-1], dict(rows[-1], corners=warped)]))
        self.assertIsNone(check([dict(rows[0], core=0., decoded_corners=rows[0]["corners"]+4), *rows[1:]]))
        self.assertIsNone(check([h for h in rows if h["tag_id"] == 7]))

    def test_camera_profile_cannot_migrate_to_other_optics_or_device(self):
        profile = dict(format=1,serial="test",camera_signature=camera_signature(self.cameras),parameters=[0]*18)
        new = checking_cameras(self.cameras,profile,"test")
        np.testing.assert_array_equal(new["cam_1"].center,self.cameras["cam_1"].center)
        with self.assertRaises(ValueError):
            checking_cameras(self.cameras,profile,"other")
        self.cameras["cam_1"].K[0,0] += 1.
        with self.assertRaises(ValueError):
            checking_cameras(self.cameras,profile,"test")

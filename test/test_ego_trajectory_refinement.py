import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from estimate_ego_exposure_clock import clock_fit
from refine_ego_trajectory import bridge_gaps, refine_recovered_rows, sample_nominal


def trajectory(t):
    poses = np.repeat(np.eye(4)[None], len(t), axis=0)
    poses[:, 0, 3] = .4*t
    poses[:, :3, :3] = Rotation.from_rotvec(np.outer(t, [0, 1., 0])).as_matrix()
    return poses


class RefinementTests(unittest.TestCase):
    def test_default_route_exports_visual_anchor_and_honors_interpolation_limit(self):
        stamps = np.arange(20) * 33000
        poses = trajectory(stamps * 1.e-6)
        info = dict(method="window_face_multiview", source_tag_ids=[2], n_views=3, source_rms=.3)
        for limit in (0, 3):
            rows = [dict(status="measured", timestamp_us=stamp, n_views=3, source_tag_ids=[2],
                         R=T[:3,:3], t=T[:3,3], filtered_R=T[:3,:3], filtered_t=T[:3,3]) for stamp,T in zip(stamps,poses)]
            for i in (7, 8, 9, 14):
                rows[i].update(status="lost", n_views=0, source_tag_ids=[])
            with patch("ego_window_recovery.recover_windows", return_value={9:(poses[9],info)}), \
                    patch("ego_bracket_images.image_bridges", return_value=({}, {})):
                audit = refine_recovered_rows(rows, Path("."), {"recording": ".", "tagsize_m": .032},
                                              {"identity_confirmed":True, "reference_available":True},
                                              ({}, {}, {"cam_0":stamps}), {2}, {14}, max_frames=limit,
                                              sync_us=1000, max_error=2.5, no_filter=True)
            self.assertEqual(audit["window_geometry"], "recording")
            self.assertEqual(rows[9]["status"], "flow_only")
            self.assertEqual(rows[9]["source_tag_ids"], [2])
            self.assertEqual(rows[14]["status"], "lost")
            self.assertEqual(set(audit["interpolation_brackets"]), {7,8} if limit else set())
            for i in audit["interpolation_brackets"]:
                self.assertEqual(rows[i]["status"], "interpolated")
                self.assertEqual(rows[i]["n_views"], 0)
                np.testing.assert_allclose(rows[i]["filtered_t"], poses[i,:3,3])

    def test_bracketed_depth_requires_a_native_decode_and_two_sided_multiview_support(self):
        from refine_ego_trajectory import apply_bracketed_depth
        from track_ego_apriltag import Camera, object_points, project_pose

        camera = Camera("cam_0", np.diag([400., 400., 1.]), np.zeros(4), np.eye(3), np.zeros(3))
        stamps = np.arange(7) * 33000
        poses = np.repeat(np.eye(4)[None], 7, axis=0)
        poses[:, 2, 3] = .5
        poses[3, 2, 3] = .52
        pixels = project_pose(camera, np.eye(3), np.array([0, 0, .5]), object_points(.032))
        rows = [dict(n_views=1 if i == 3 else 2, source_tag_ids=[2]) for i in range(7)]
        status = np.full(7, "measured", dtype="U16")
        data = dict(timestamp_us=stamps, T_cam0_global_filtered=poses.copy(), status=status)
        layout = {"T_reference_tag": {"2": np.eye(4).tolist()}}
        obs = dict(tag_id=2, camera=camera.id, source="decoded", hamming=0, timestamp_us=int(stamps[3]),
                   corners=pixels.tolist())
        with TemporaryDirectory() as directory:
            track = Path(directory)
            (track/"tag_2").mkdir()
            path = track/"tag_2"/"selected_observations_cam_0.json"
            def update(excluded):
                return apply_bracketed_depth(rows, data, {camera.id: camera}, track, layout, .032, 1000, 2.5, excluded)
            self.assertEqual(update(set()), {})
            for delta in (8, 0):
                obs["corners"] = (pixels + delta).tolist()
                path.write_text(json.dumps({"frames": [None]*3 + [obs]}))
                if delta:
                    self.assertEqual(update(set()), {})
            self.assertEqual(update({3}), {})
            status[4] = "interpolated"
            self.assertEqual(update(set()), {})
            status[4] = "measured"
            self.assertEqual(set(update(set())), {3})
            np.testing.assert_allclose(rows[3]["filtered_t"], [0, 0, .5])
            np.testing.assert_array_equal(data["T_cam0_global_filtered"][:, :3, :3], poses[:, :3, :3])

    def test_bounded_bridge_uses_real_timestamps_and_visual_anchors(self):
        t = np.arange(20)/30.
        t[8:12] += .001
        poses = trajectory(t)
        status = np.full(20, "measured", dtype="U12")
        status[6:10] = "lost"
        original = poses.copy()
        poses[6:10] = np.nan
        added = bridge_gaps(t, status, poses, 4)
        self.assertEqual(set(added), {6, 7, 8, 9})
        for i, (pose, a, b) in added.items():
            np.testing.assert_allclose(pose, original[i], atol=1e-12)
            self.assertEqual((a,b), (5,10))
        self.assertFalse(bridge_gaps(t, status, poses, 3))
        self.assertFalse(bridge_gaps(t, status, poses, 4, {8}))
        status[5] = "interpolated"
        self.assertFalse(bridge_gaps(t, status, poses, 4))
        status[:6] = "lost"
        self.assertFalse(bridge_gaps(t, status, poses, 18))

    def test_reversal_is_not_bridged(self):
        t = np.arange(18)/30.
        poses = trajectory(t)
        status = np.full(len(t), "measured", dtype="U12")
        status[7:11] = "lost"
        poses[11:,0,3] = poses[6,0,3] - .5*(t[11:]-t[11])
        self.assertFalse(bridge_gaps(t, status, poses, 4))

    def test_exposure_sign_and_missing_brackets(self):
        t = np.arange(8)/30.
        offset = -.01
        original = trajectory(t + offset)
        status = np.array(["measured"]*8)
        status[3] = "lost"
        out, parents, fraction = sample_nominal(t, status, original, offset)
        valid = parents[:, 0] >= 0
        np.testing.assert_array_equal(valid, [1,1,0,0,1,1,1,0])
        np.testing.assert_allclose(out[valid], trajectory(t)[valid], atol=1e-12)
        np.testing.assert_allclose(fraction[valid], .3)
        np.testing.assert_array_equal(parents[4], [4,5])
        original = trajectory(t+.01)
        out, parents, _ = sample_nominal(t, status, original, .01)
        np.testing.assert_array_equal(parents[:,0]>=0, [0,1,1,0,0,1,1,1])
        valid = parents[:,0]>=0
        np.testing.assert_allclose(out[valid], trajectory(t)[valid], atol=1e-12)

    def test_clock_uses_head_motion_and_recovers_signed_offset(self):
        t = np.arange(420)/30.
        g = np.arange(-.2, t[-1]+.2, .001)
        omega = np.c_[np.sin(2.4*g), .4*np.cos(4.1*g), .65*np.sin(3*g+.6)]
        integral = np.c_[-np.cos(2.4*g)/2.4, .4*np.sin(4.1*g)/4.1, -.65*np.cos(3*g+.6)/3]
        a = np.arange(0,len(t)-2,2)
        b = a+2
        delta = -.008
        values = np.column_stack([np.interp(t[b]+delta,g,x)-np.interp(t[a]+delta,g,x) for x in integral.T])
        observations = np.c_[a,b,values,np.full(len(a),80)]
        estimates = clock_fit(t,g,omega,observations)
        self.assertAlmostEqual(estimates["full"]["gyro_offset_ms"], -8., delta=.25)
        with self.assertRaisesRegex(ValueError, "variation"):
            clock_fit(t,g,omega,np.c_[a,b,np.zeros_like(values),np.full(len(a),80)])

from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ego_exposure_recovery import certified_pose, reference_position
from ego_offline_filter import smooth_offline
from ego_relative_recovery import verified_relative_fit
from track_ego_apriltag import Camera, object_points, project_pose


class PrecisionRecoveryTests(unittest.TestCase):
    def test_exposure_recovery_requires_both_reference_position_and_independent_face_rotation(self):
        K = np.array([[500., 0., 320.], [0., 500., 240.], [0., 0., 1.]])
        cams = {c: Camera(c, K, np.zeros(4), np.eye(3), np.array(t))
                for c, t in zip("abc", ([0., 0., 0.], [-.1, 0., 0.], [0., -.1, 0.]))}
        t = np.array([.02, .01, .5])
        size = .032
        points, transforms, obs = {}, {}, []
        for k, angle in enumerate((0., .5, -.7)):
            T = np.eye(4)
            T[:3, :3] = Rotation.from_rotvec([0., angle, 0.]).as_matrix()
            T[:3, 3] = [k*.02, k*.003, 0.]
            points[k] = object_points(size) @ T[:3, :3].T + T[:3, 3]
            transforms[str(k)] = T
            for c in cams:
                q = project_pose(cams[c], np.eye(3), t, points[k])
                obs.append(dict(camera=c, tag_id=k, corners=q, raw=q, anchors=[0, 1], directions=(q, q),
                                offsets=(np.zeros_like(q), np.zeros_like(q)), source="forward_flow"))
        alignment = dict(reference_tag_id=0, T_reference_tag=transforms)
        args = (cams, points, size, alignment, 2.5, .8)
        position = reference_position(obs[:4], *args)
        self.assertIsNotNone(position)
        self.assertIsNone(reference_position(obs[:3], *args))
        fit, _ = certified_pose((obs, obs), position, obs[:3], *args)
        np.testing.assert_allclose(fit["t"], t, atol=1e-7)
        np.testing.assert_allclose(fit["R"], np.eye(3), atol=1e-6)
        self.assertIsNone(certified_pose((obs, obs), position, obs[:2], *args))
        self.assertIsNone(certified_pose((obs, obs[:-3]), position, obs[:3], *args))
        self.assertIsNone(certified_pose((obs + [obs[0]], obs), position, obs[:3], *args))
        wrong = (position[0] + [.003, 0., 0.], position[1], position[2])
        self.assertIsNone(certified_pose((obs, obs), wrong, obs[:3], *args))

    def test_centered_fit_preserves_acceleration_and_rejects_influence_across_a_gap(self):
        rows = []
        for i in range(41):
            time = i / 60
            t = np.array([time, time*time, 0.4])
            R = Rotation.from_rotvec([0., 0., .5*time + time*time]).as_matrix()
            if i > 20:
                t += [1., 0., 0.]
            rows.append(dict(time_s=time, status="measured", t=t, R=R))
        rows[20] = dict(status="lost", time_s=20/60)
        rows[30].update(status="interpolated", t=np.zeros(3))
        smooth_offline(rows, 4.)
        self.assertNotIn("filtered_t", rows[20])
        for row in rows[:20] + rows[21:]:
            np.testing.assert_allclose(row["filtered_t"], row["t"], atol=1e-10)
            np.testing.assert_allclose(row["filtered_R"], row["R"], atol=1e-10)

    def test_centered_filter_removes_alternating_noise_from_constant_speed_motion(self):
        rows = []
        for i in range(31):
            time = i / 60
            jitter = .0005 * (-1)**i
            rows.append(dict(status="measured", time_s=time, t=np.array([time + jitter, 0., .5]),
                             R=Rotation.from_rotvec([0., 0., time + 8*jitter]).as_matrix()))
        smooth_offline(rows, 4.)
        for row in rows[5:-5]:
            self.assertLess(abs(row["filtered_t"][0] - row["time_s"]), .0001)
            angle = Rotation.from_matrix(row["filtered_R"]).as_rotvec()[2]
            self.assertLess(abs(angle - row["time_s"]), .0008)

    def test_relative_fit_requires_distinct_views_faces_and_consistent_directions(self):
        K = np.array([[500., 0., 320.], [0., 500., 240.], [0., 0., 1.]])
        rc = np.eye(3)
        cams = {c: Camera(c, K, np.zeros(4), rc, np.array(t))
                for c, t in zip("abc", ([0., 0., 0.], [-.1, 0., 0.], [0., -.1, 0.]))}
        transforms = {}
        points = {}
        obs = []
        t = np.array([.02, .01, .5])
        for k, angle in enumerate((0., .6, -.6)):
            offset = np.eye(4)
            offset[:3, :3] = Rotation.from_rotvec([0., angle, 0.]).as_matrix()
            offset[:3, 3] = [k*.02, k*.003, 0.]
            transforms[str(k)] = offset
            points[k] = object_points(.032) @ offset[:3, :3].T + offset[:3, 3]
            for c, camera in cams.items():
                q = project_pose(camera, rc, t, points[k])
                obs.append(dict(camera=c, tag_id=k, corners=q, directions=(q, q), raw=q,
                                anchors=([1, 2], [8, 9]), source="forward_flow"))
        def check(hits):
            return verified_relative_fit(hits, cams, points, .032, {"T_reference_tag": transforms}, 2.5, .8)
        fit, _ = check(obs)
        np.testing.assert_allclose(fit["t"], t, atol=1e-7)
        self.assertIsNone(check(obs[:-3]))
        self.assertIsNone(check([o for o in obs if o["camera"] != "b"]))
        conflict = [dict(o, directions=(o["corners"] - [3, 0], o["corners"] + [3, 0])) for o in obs]
        self.assertIsNone(check(conflict))

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from track_ego_apriltag import Camera, matrix, object_points, project_pose
from select_ego_layout_replay import supported_change
from validate_ego_layout import replay_offsets, validate


class GripperLayoutTests(unittest.TestCase):
    def test_pose_selection_requires_position_and_rotation_to_agree_for_all_views(self):
        K = np.array([[480., 0., 320.], [0., 480., 240.], [0., 0., 1.]])
        cameras = {k: Camera(k, K, np.zeros(4), np.eye(3), np.array(t))
                   for k, t in zip("abcd", ([.08, 0., 0.], [-.08, 0., 0.], [0., .07, 0.], [0., -.07, 0.]))}
        size = .032
        target = matrix(Rotation.from_rotvec([.2, -.1, 0.]).as_matrix(), [.03, -.02, .45])
        hits = [dict(camera=k, source="decoded", tag_id=2, corners=project_pose(
            cam, target[:3, :3], target[:3, 3], object_points(size))) for k, cam in cameras.items()]
        previous = target.copy()
        previous[:3, 3] += [.001, 0., 0.]
        previous[:3, :3] = target[:3, :3] @ Rotation.from_rotvec([.02, 0., 0.]).as_matrix()
        self.assertTrue(supported_change([previous]*2, [target]*2, hits, cameras, size, 1.5))
        self.assertFalse(supported_change([target]*2, [previous]*2, hits, cameras, size, 1.5))
        self.assertFalse(supported_change(None, [target]*2, hits[:2], cameras, size, 1.5))
        self.assertFalse(supported_change(None, [target]*2, hits[:2] + hits[:1], cameras, size, 1.5))
        bad = [*hits[:3], dict(hits[3], corners=hits[3]["corners"] + [4., 0.])]
        self.assertFalse(supported_change(None, [target]*2, bad, cameras, size, 1.5))

    def test_replay_with_refined_private_tag_preserves_other_tags_in_user_reference(self):
        ref, private, aux = 3, 8, 4
        old = {ref: np.eye(4), private: matrix(Rotation.from_rotvec([.2, .1, -.3]).as_matrix(), [.01, .02, .04]),
               aux: matrix(np.eye(3), [.04, .02, 0.])}
        offsets = {tag: np.linalg.solve(old[private], T) for tag, T in old.items()}
        better = old[private].copy()
        better[:3, 3] += [.001, 0., .002]
        case = dict(previous_T_reference_tag={str(k): T.tolist() for k, T in old.items()},
                    validated_T_reference_tag={str(private): better.tolist()}, comparisons={"8": {"accepted": True}})
        new = replay_offsets(offsets, ref, private, case)
        np.testing.assert_allclose(new[private], np.eye(4), atol=1e-12)
        for tag, pose in old.items():
            np.testing.assert_allclose(np.linalg.solve(new[ref], new[tag]),
                                       better if tag == private else pose, atol=1e-12)
        case["previous_T_reference_tag"][str(aux)][0][3] += .01
        with self.assertRaises(ValueError):
            replay_offsets(offsets, ref, private, case)

    def test_cross_recording_regression_rejects_locally_improved_transform(self):
        def side(name, delta):
            samples = np.tile(np.eye(4), (120, 1, 1))
            samples[:, 0, 3] = delta
            return dict(recording=Path(name), folder=Path(name), frames=120, first_stamp=ord(name),
                        config=("tag36h11", .032, 2, 7, (2, 7)),
                        alignment={"T_reference_tag": {"2": np.eye(4).tolist(), "7": np.eye(4).tolist()}},
                        pairs={7: (np.arange(120), samples)}, previous_inliers={13})
        a, b = side("a", .002), side("b", 0.)
        with patch("validate_ego_layout.load_side", side_effect=[a, b]):
            case = validate([Path("a"), Path("b")], 1)["recordings"][0]
        self.assertTrue(case["comparisons"]["7"]["same_recording"]["passes"])
        self.assertFalse(case["comparisons"]["7"]["accepted"])
        self.assertNotIn(13, case["comparisons"]["7"]["validation"])
        self.assertEqual(case["validated_T_reference_tag"], {})
        b["recording"] = a["recording"]
        with patch("validate_ego_layout.load_side", side_effect=[a, b]), self.assertRaises(ValueError):
            validate([Path("a"), Path("b")], 1)
        b.update(recording=Path("copy"), first_stamp=a["first_stamp"])
        with patch("validate_ego_layout.load_side", side_effect=[a, b]), self.assertRaises(ValueError):
            validate([Path("a"), Path("copy")], 1)


if __name__ == "__main__":
    unittest.main()

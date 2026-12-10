from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_ego_recordings import bidirectional_flow_rotation, compare_tracking


class RecordingEvaluationTests(unittest.TestCase):
    def test_flow_trial_requires_measured_endpoints_and_contiguous_timestamps(self):
        states = np.array(["flow_only", "measured", "flow_only", "flow_only", "measured", "flow_only",
                           "interpolated", "measured", "flow_only", "measured", "flow_only"])
        ts = np.arange(len(states), dtype=float) / 60
        ts[9:] += .25
        R = Rotation.from_rotvec(np.arange(len(states))[:, None] * [[.02, .03, .01]]).as_matrix()
        filtered, affected = bidirectional_flow_rotation(states, ts, R, R, 4.)
        self.assertEqual(np.flatnonzero(affected).tolist(), [2, 3])
        np.testing.assert_array_equal(filtered[~affected], R[~affected])

    def test_paired_coverage_counts_interpolation_separately_and_uses_common_start(self):
        def timeline(states):
            T = np.tile(np.eye(4), (len(states), 1, 1))
            states = np.array(states)
            T[states == "lost"] = np.nan
            return dict(status=states, timestamp_us=np.arange(len(T)), identity=("rec", "f", .032, 0, (0,)),
                        T_cam0_global_raw=T, T_cam0_global_filtered=T)
        before = timeline(["lost", "measured", "lost", "lost", "flow_only"])
        after = timeline(["lost", "lost", "measured", "interpolated", "flow_only"])
        paired = compare_tracking(before, after)
        self.assertEqual(paired["common_start"], 1)
        self.assertEqual(paired["lost_to_visual"], [2])
        self.assertEqual(paired["visual_to_nonvisual"], [1])
        self.assertEqual(paired["after"]["interpolated"], 1)
        self.assertEqual(paired["filtered"]["common_exact"], 1)
        empty = timeline(["lost", "lost"])
        never_measured = compare_tracking(empty, empty)
        self.assertIsNone(never_measured["common_start"])
        self.assertEqual(never_measured["after"]["evaluation_frames"], 0)
        after["timestamp_us"] += 1
        with self.assertRaises(ValueError):
            compare_tracking(before, after)


if __name__ == "__main__":
    unittest.main()

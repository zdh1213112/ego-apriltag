"""Check family discovery and metric edge measurement without a supplied tag size."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from ego_detector import create_detector
from inspect_ego_apriltag import APRILTAG_FAMILIES, image_tags, main, measure_detection_edge, summarize_recording_tags
from track_ego_apriltag import Camera, object_points, project_pose


class TagInspectionTests(unittest.TestCase):
    def test_identifies_example_from_each_apriltag_family(self):
        detectors = {family: create_detector(family) for family in APRILTAG_FAMILIES}
        for expected in APRILTAG_FAMILIES:
            with self.subTest(family=expected):
                image = cv2.imread(str(ROOT / f"tag_family_examples/apriltag/{expected}/id_0002.png"))
                self.assertIsNotNone(image)
                matches, ambiguities = image_tags(image, detectors)
                self.assertEqual([(row["family"], row["id"], row["hamming"]) for row in matches], [(expected, 2, 0)])
                self.assertEqual(ambiguities, [])

    def test_image_command_saves_detection_edges_and_preview(self):
        photo = ROOT / "tag_family_examples/apriltag/tagStandard41h12/id_0001.png"
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()) as stdout:
            main([str(photo), "--output", directory])
            result = json.loads((Path(directory) / "summary.json").read_text())
            self.assertEqual(result["mode"], "image")
            entry, = result["tags"]
            self.assertEqual((entry["family"], entry["id"]), ("tagStandard41h12", 1))
            # The detection square occupies five 40 px cells in this example.
            np.testing.assert_allclose(entry["edges_px"], [200.] * 4, atol=1.)
            self.assertNotIn("tagsize_m", entry)
            self.assertIn("毫米边长需要已知尺度", stdout.getvalue())
            self.assertIsNotNone(cv2.imread(str(Path(directory) / "preview.jpg")))

    def test_overlapping_equal_hamming_decodes_are_reported_as_ambiguous(self):
        image = np.zeros((100, 150, 3), dtype=np.uint8)
        corners = np.array([[20., 60.], [50., 60.], [50., 30.], [20., 30.]])
        a = {"id": 4, "hamming": 0, "margin": 81., "lb-rb-rt-lt": corners}
        b = {"id": 2, "hamming": 0, "margin": 78., "lb-rb-rt-lt": corners + 1}
        separate = {**a, "lb-rb-rt-lt": corners + [65, 0]}
        detectors = {"tag36h11": Mock(**{"detect.return_value": [a, separate]}),
                     "tag36h10": Mock(**{"detect.return_value": [b]})}
        matches, ambiguities = image_tags(image, detectors)
        match, = matches
        self.assertEqual((match["family"], match["id"]), ("tag36h11", 4))
        np.testing.assert_allclose(match["corners"], separate["lb-rb-rt-lt"])
        group, = ambiguities
        self.assertEqual({(row["family"], row["id"]) for row in group}, {("tag36h11", 4), ("tag36h10", 2)})

    @staticmethod
    def cameras_and_observations(size):
        K = np.array([[501., 0., 320.], [0., 495., 240.], [0., 0., 1.]])
        cameras = {f"cam_{i}": Camera(f"cam_{i}", K, np.array([.07, -.01, .001, .0001]),
                                       Rotation.from_euler("y", .17 * i).as_matrix(), np.array([-.1 * i, 0., 0.]))
                   for i in range(3)}
        corners = object_points(size)
        rotation = Rotation.from_euler("xyz", [.35, .31, -.16]).as_matrix()
        rows = [dict(camera=camera.id, family="tag36h11", id=7, hamming=0,
                     corners=project_pose(camera, rotation, [.1, -.03, .54], corners)) for camera in cameras.values()]
        return cameras, rows

    def test_recovers_metric_edge_with_two_consistent_fisheye_views(self):
        for edge_m in (.024, .030):
            with self.subTest(size=edge_m):
                cameras, observations = self.cameras_and_observations(edge_m)
                bad = {**observations[-1], "corners": observations[-1]["corners"] + [50, 75]}
                size = measure_detection_edge([*observations[:2], bad], cameras, 2.5)
                self.assertAlmostEqual(size, edge_m, places=7)
                self.assertIsNone(measure_detection_edge(observations[:1], cameras, 2.5))

    def test_recording_reports_size_only_with_consistent_unique_instances(self):
        cameras, rows = self.cameras_and_observations(.030)
        measured, = summarize_recording_tags([rows] * 3, cameras, 2.5)
        self.assertEqual(measured["measurement_status"], "measured")
        self.assertEqual(measured["identification_status"], "confirmed")
        self.assertEqual(measured["measurement_frames"], 3)
        self.assertAlmostEqual(measured["tagsize_m"], .030, places=7)

        second = {**rows[0], "corners": rows[0]["corners"] + [100, 0]}
        cases = (([rows], "insufficient_samples"),
                 ([rows, rows, rows, [*rows, second]], "duplicate_id"),
                 ([rows] * 3 + [self.cameras_and_observations(.024)[1]] * 3, "inconsistent_size"))
        for frames, status in cases:
            with self.subTest(status=status):
                result, = summarize_recording_tags(frames, cameras, 2.5)
                self.assertEqual(result["measurement_status"], status)
                self.assertIsNone(result["tagsize_m"])

        weak = {**rows[0], "hamming": 1}
        candidate, = summarize_recording_tags([[weak]] * 3, cameras, 2.5)
        self.assertEqual(candidate["identification_status"], "candidate")
        self.assertIsNone(candidate["tagsize_m"])


if __name__ == "__main__":
    unittest.main()

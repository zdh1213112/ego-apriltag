"""Check blur localization on raw pixels and the independent-view acceptance criteria."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ego_blurred_faces import BlurredFaces, collect_view, smear_pattern, SQUARE, verified_pose
from track_ego_apriltag import Camera, object_points, project_pose


class BlurredFaceTests(unittest.TestCase):
    def test_blurred_identity_and_center_are_recovered_in_the_current_image(self):
        matcher = BlurredFaces('tag36h11', [2, 3, 7])
        velocity = np.float32([9., 2.])
        image = np.full((130, 160), 245, np.uint8)
        image[33:93, 45:105] = smear_pattern(matcher.patterns[2], velocity)
        expected = SQUARE + np.float32([45, 33])
        found, quality = matcher.locate(image, 2, expected + np.float32([2., -1.5]), velocity)
        np.testing.assert_allclose(found, expected, atol=.65)
        self.assertGreater(quality['core'], .9)
        self.assertIsNone(matcher.locate(image, 3, expected, velocity))
        self.assertIsNone(matcher.locate(np.full_like(image, 130), 2, expected, velocity))

    def test_gap_spanning_multiple_decode_blocks_keeps_both_temporal_paths(self):
        class Capture:
            def set(self, _, frame):
                self.index = int(frame)
                return True

            def read(self):
                value = self.index
                self.index += 1
                return True, np.full((2, 2, 3), value, np.uint8)

        class Matcher:
            def walk(self, images, frames, tag, seed, reads, history):
                previous = history.get(tag)
                found = {}
                for i in frames:
                    if previous is None and i not in reads:
                        continue
                    if previous is not None:
                        self_test.assertEqual(abs(previous - i), 1)
                    self_test.assertEqual(images[i][0, 0], i)
                    found[i] = dict(corners=SQUARE, core=1., identity_margin=.5, registration=1.)
                    previous = i
                history[tag] = previous
                return found

        self_test = self
        status = np.full(170, 'lost', dtype='U12')
        status[[0, -1]] = 'measured'
        frames = np.arange(len(status))
        t = np.broadcast_to(np.eye(4), (len(status), 4, 4)).copy()
        t[:, 2, 3] = .5
        camera = Camera('test', np.eye(3), np.zeros(4), np.eye(3), np.zeros(3))
        hits = collect_view(camera, Capture(), frames, frames * 33333, status, t, {2: object_points(.032)},
                            {2: {0: SQUARE, 169: SQUARE}}, Matcher())
        self.assertEqual(set(hits), set(frames[1:-1]))
        self.assertTrue(all(v[0]['directions'] == 2 for v in hits.values()))

    def test_square_needs_independent_camera_holdouts_and_two_bidirectional_views(self):
        K = np.array([[520., 0., 320.], [0., 520., 240.], [0., 0., 1.]])
        cameras = {name: Camera(name, K, np.zeros(4), np.eye(3), np.array(t))
                   for name, t in zip('abc', ([0., 0., 0.], [-.09, 0., 0.], [0., -.10, 0.]))}
        points = {2: object_points(.032)}
        center = np.array([.01, .014, .48])
        hits = [dict(camera=c, tag_id=2, directions=2, core=.92, margin=.4,
                     corners=project_pose(cam, np.eye(3), center, points[2])) for c, cam in cameras.items()]
        def solve(obs, limit=2.5):
            return verified_pose(obs, cameras, points, {2: np.eye(4)}, 2, .032, limit)
        pose, audit = solve(hits)
        np.testing.assert_allclose(pose[:3, 3], center, atol=1.e-7)
        self.assertLess(audit['holdout_px'], 1.e-5)
        self.assertIsNone(solve(hits[:2]))
        self.assertIsNone(solve(hits + hits[:1]))
        self.assertIsNone(solve([dict(h, directions=1) for h in hits]))
        self.assertIsNone(solve(hits[:2] + [dict(hits[2], corners=hits[2]['corners']+[0., 5.])]))
        self.assertIsNone(solve(hits[:2] + [dict(hits[2], corners=hits[2]['corners']+[.2, .1])], .01))

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ego_blurred_faces import SIZE, SQUARE
from ego_photometric_pose import ExposurePatterns, crop_faces, photometric_pose
from ego_pattern_recovery import NATIVE_ORDER, PatternDecoder
from ego_texture_recovery import candidate_windows, track_face, verified_texture
from ego_turn_refit import pose_difference, turn_candidates
from track_ego_apriltag import Camera, object_points, project_pose


class TextureRecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        K = np.array([[650., 0., 240.], [0., 650., 180.], [0., 0., 1.]])
        cls.cameras = {str(i): Camera(str(i), K, np.zeros(4), np.eye(3), np.array([x, y, 0.]), 480, 360)
                       for i, (x, y) in enumerate(((0, 0), (.065, 0), (0, -.04)))}
        cls.points = {t: object_points(.032)+[x, y, 0.] for t, x, y in [(0, 0., 0.), (1, .06, 0.), (2, 0., .06)]}
        cls.pose = np.eye(4)
        cls.pose[:3, 3] = [-.025, -.025, .38]
        cls.patterns = ExposurePatterns("tag36h11", list(cls.points))
        dictionary = PatternDecoder("tag36h11", list(cls.points))
        cls.images = {}
        for name, cam in cls.cameras.items():
            im = np.full((360, 480), 235, np.uint8)
            for tag, xyz in cls.points.items():
                quad = np.float32(project_pose(cam, cls.pose[:3,:3], cls.pose[:3,3], xyz)[NATIVE_ORDER] - .5)
                template = dictionary.templates[dictionary.labels.index((tag, 0))]
                template = cv2.resize(template, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
                H = cv2.getPerspectiveTransform(SQUARE, quad)
                warped = cv2.warpPerspective(template, H, (480, 360), borderValue=255)
                im = np.minimum(im, warped)
            cls.images[name] = cv2.GaussianBlur(im, (5,5), 1.)

    def test_static_faces_recover_from_pixels_and_reject_blank_or_single_face(self):
        seed = self.pose.copy()
        seed[0,3] += .001
        crops = {n: crop_faces(image, self.cameras[n], seed, self.points) for n, image in self.images.items()}
        result = photometric_pose(crops, self.cameras, self.points, self.patterns, seed, {}, 2.5)
        self.assertIsNotNone(result)
        poses, details = result
        self.assertEqual(details["source_tag_ids"], [0, 1, 2])
        self.assertTrue(np.all(np.array(pose_difference(poses["raw"], self.pose)) < [1., 1.]))
        self.assertIsNone(photometric_pose(crops, self.cameras, {0: self.points[0]}, self.patterns, seed, {}, 2.5))
        blank = {n: (np.full_like(image, 128), origin) for n, (image, origin) in crops.items()}
        self.assertIsNone(photometric_pose(blank, self.cameras, self.points, self.patterns, seed, {}, 2.5))

    def test_texture_paths_and_independent_holdouts(self):
        hits = []
        for name, camera in self.cameras.items():
            image = self.images[name]
            for tag, xyz in self.points.items():
                trace = track_face([image]*3, camera, xyz, (self.pose, self.pose))
                self.assertIsNotNone(trace)
                features, pixels = trace
                for direction in (0, 1):
                    hits.append((name, tag, direction, features, pixels[1]))
        self.assertIsNotNone(verified_texture(hits, self.cameras, self.pose, 2.5))
        self.assertIsNone(verified_texture([h for h in hits if h[1]==0], self.cameras, self.pose, 2.5))
        self.assertIsNone(verified_texture([h for h in hits if h[2]==0], self.cameras, self.pose, 2.5))
        corrupt = [(n, t, d, xyz, xy+(8 if d else 0)) for n, t, d, xyz, xy in hits]
        self.assertIsNone(verified_texture(corrupt, self.cameras, self.pose, 2.5))

    def test_windows_do_not_cross_exclusions_or_irregular_camera_time(self):
        poses = np.repeat(self.pose[None], 5, axis=0)
        rows = [dict(n_valid_tags=t, n_views=t) for t in (2,2,1,2,0)]
        d = dict(timestamp_us=np.arange(5)*33333, status=np.array(["measured"]*4+["lost"]),
                 T_cam0_global_raw=poses, T_cam0_global_filtered=poses)
        poses[2,:3,:3] = np.diag([-1.,1.,-1.])
        self.assertIn(2, turn_candidates(rows,d,set()))
        self.assertEqual(list(candidate_windows(rows,d,set())), [(1,3,[2])])
        self.assertFalse(list(candidate_windows(rows,d,{1})))
        d["timestamp_us"][3:] += 120000
        self.assertFalse(list(candidate_windows(rows,d,set())))
        self.assertFalse(turn_candidates(rows,d,set()))

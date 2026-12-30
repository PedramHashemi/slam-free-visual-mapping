import unittest

import numpy as np

from tracking.persistent_landmarks import Tracker
from vision.feature_detection import Features, OrbExtractor
from vision.image_matching import match_orb


class RecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        image = np.random.default_rng(16).integers(256, size=(240, 320), dtype=np.uint8)
        cls.view = OrbExtractor(200)(image)
        cls.empty = Features([], np.empty((0, 32), np.uint8))

    def test_gap_boundary(self):
        for limit, missed in [(0, 1), (2, 2), (2, 3)]:
            with self.subTest(limit=limit, missed=missed):
                tracker = Tracker(limit)
                tracker.update(self.view, [])
                for _ in range(missed):
                    tracker.update(self.empty, [])
                tracks = tracker.update(self.view, [])
                if missed <= limit:
                    self.assertGreater(tracker.recovered, 100)
                    for i, hit in tracker.evidence.items():
                        self.assertEqual(tracks[i], (i, 2))
                        self.assertEqual(hit.source_frame, 0)
                        self.assertTrue(0 < hit.confidence < 1)
                else:
                    self.assertEqual(tracker.recovered, 0)
                    self.assertTrue(all(age == 1 for _, age in tracks))

    def test_competing_historical_ids(self):
        tracker = Tracker()
        # Simulate a missed association between two indistinguishable views.
        tracker.update(self.view, [])
        tracker.update(self.view, [])
        tracker.update(self.empty, [])
        tracks = tracker.update(self.view, [])
        self.assertGreater(len(tracker.ambiguous), 100)
        self.assertEqual(tracker.recovered, 0)
        for i, options in tracker.ambiguous.items():
            self.assertEqual(len(options), 2)
            self.assertNotIn(tracks[i][0], options)

    def test_partial_occlusion(self):
        tracker = Tracker()
        tracker.update(self.view, [])
        partial = Features(self.view.points[:100], self.view.descriptors[:100])
        tracker.update(partial, match_orb(self.view, partial)[1])
        direct = match_orb(partial, self.view)[1]
        tracks = tracker.update(self.view, direct)
        self.assertGreater(tracker.recovered, 50)
        self.assertEqual(len(set(t for t, _ in tracks)), len(tracks))
        for m in direct:
            self.assertEqual(tracker.evidence[m.trainIdx].source_frame, 1)

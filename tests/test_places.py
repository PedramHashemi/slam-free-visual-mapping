import unittest

from localization.place_recognition import decide
from mapping.location_nodes import segment


class PlaceTests(unittest.TestCase):
    def test_segmentation_limits_drift_and_splits_missing_frames(self):
        frames = [(0, range(40)), (1, range(20, 60)), (2, range(40, 80)),
                  (3, range(4)), (4, range(40, 80)), (6, range(40, 80))]
        self.assertEqual(segment(frames), {0: 0, 1: 0, 2: 2, 4: 4, 6: 6})

    def test_recognition_requires_persistent_support_and_clear_margin(self):
        strong = dict(place=3, score=.8, persistent=12)
        weak = dict(place=1, score=.3, persistent=0)
        close = dict(place=5, score=.7, persistent=10)
        self.assertEqual(decide([])["status"], "unknown")
        self.assertEqual(decide([weak])["status"], "unknown")
        self.assertEqual(decide([weak, strong])["status"], "recognized")
        result = decide([close, strong])
        self.assertEqual(result["status"], "ambiguous")
        self.assertEqual(result["candidates"], [strong, close])
        self.assertEqual(decide([strong], overflow=True)["status"], "ambiguous")

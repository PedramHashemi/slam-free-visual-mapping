import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from memory.observations import read_sequence
from vision.__main__ import run
from vision.feature_detection import Features, OrbExtractor
from vision.image_matching import verify_geometry


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.output = self.folder / "result"

    def write(self, images):
        for i, image in enumerate(images):
            self.assertTrue(cv2.imwrite(str(self.folder / f"{i:04}.png"), image))

    def test_sampling(self):
        self.write([np.zeros((64, 64), np.uint8)] * 11)
        frames = read_sequence(self.folder, 10)
        self.assertEqual([f.timestamp for f in frames], [0, .4, .7, 1])
        self.assertEqual(len(list(read_sequence(self.folder, 2))), 11)

    def test_invalid_inputs(self):
        for rate in (0, -1, float("nan"), 3):
            with self.assertRaises(ValueError):
                list(read_sequence(self.folder, rate))
        (self.folder / "bad.png").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "Cannot decode"):
            list(read_sequence(self.folder, 3))

    def test_outliers(self):
        points = [cv2.KeyPoint(float(i % 5 * 20), float(i // 5 * 20), 8)
                  for i in range(20)]
        features = Features(points, np.zeros((20, 32), np.uint8))
        matches = [cv2.DMatch(i, i if i < 16 else 35 - i, 0.) for i in range(20)]
        kept = verify_geometry(features, features, matches)
        self.assertEqual([m.queryIdx for m in kept], list(range(16)))

    def test_translation_and_occlusion(self):
        image = np.random.default_rng(42).integers(256, size=(320, 480), dtype=np.uint8)
        shifted = np.roll(image, 6, axis=1)
        self.write([image, shifted, np.zeros_like(image), image])
        run(read_sequence(self.folder, 3), self.output, OrbExtractor(500))
        first, second, blank, last = map(
            json.loads, (self.output / "frames.jsonl").read_text().splitlines()
        )
        self.assertLessEqual(first["features"], 500)
        self.assertGreater(second["inliers"], 50)
        before = {t["id"]: t["xy"] for t in first["tracks"]}
        shifts = [np.subtract(t["xy"], before[t["id"]]) for t in second["tracks"]
                  if t["id"] in before]
        self.assertEqual(len(shifts), second["inliers"])
        np.testing.assert_allclose(np.median(shifts, axis=0), [6, 0], atol=.5)
        self.assertEqual(blank["lost"], second["features"])
        self.assertEqual(last["longest_active"], 3)
        self.assertGreater(last["recovered"], 50)
        self.assertEqual(len({t["id"] for t in last["tracks"]}), last["features"])
        self.assertGreater(len(before.keys() & {t["id"] for t in last["tracks"]}), 50)
        self.assertEqual(len(list(self.output.glob("*.jpg"))), 3)

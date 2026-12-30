from collections import defaultdict
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Features:
    points: list
    descriptors: np.ndarray


class OrbExtractor:
    def __init__(self, limit=1000):
        if limit < 1:
            raise ValueError("Feature limit must be positive")
        self.limit = limit
        self.orb = cv2.ORB_create(nfeatures=limit * 3)

    def __call__(self, image):
        height, width = image.shape
        if min(height, width) < 64:
            return Features([], np.empty((0, 32), np.uint8))
        points, descriptors = self.orb.detectAndCompute(image, None)
        if not points:
            return Features([], np.empty((0, 32), np.uint8))

        # Rank within each grid cell, then take one from each before
        # giving any cell a second slot. Sparse cells waste no quota.
        counts = defaultdict(int)
        ranked = []
        for i in sorted(range(len(points)), key=lambda i: -points[i].response):
            x, y = points[i].pt
            cell = int(x * 8 / width), int(y * 6 / height)
            ranked.append((counts[cell], i))
            counts[cell] += 1
        indices = [i for _, i in sorted(ranked, key=lambda pair: pair[0])[:self.limit]]
        return Features([points[i] for i in indices], descriptors[indices])

import cv2
import numpy as np

from vision.feature_detection import Features


def verify_geometry(previous, current, matches):
    """Conservative local similarity model for short frame intervals."""
    if len(matches) < 8:
        return []
    source = np.float32([previous.points[m.queryIdx].pt for m in matches])
    target = np.float32([current.points[m.trainIdx].pt for m in matches])
    model, mask = cv2.estimateAffinePartial2D(
        source, target, method=cv2.RANSAC, ransacReprojThreshold=3.0
    )
    if model is None or mask.sum() < max(8, len(matches) * 0.4):
        return []
    return [m for m, keep in zip(matches, mask.ravel()) if keep]


def match_orb(previous: Features, current: Features):
    """Return descriptor candidate count and one-to-one geometric inliers."""
    if min(len(previous.points), len(current.points)) < 8:
        return 0, []
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    def candidates(a, b):
        pairs = matcher.knnMatch(a.descriptors, b.descriptors, k=2)
        return {m.queryIdx: m for m, second in pairs
                if m.distance < 0.75 * second.distance}

    forward = candidates(previous, current)
    reverse = candidates(current, previous)
    mutual = [m for m in forward.values() if m.trainIdx in reverse
              and reverse[m.trainIdx].trainIdx == m.queryIdx]
    return len(mutual), verify_geometry(previous, current, mutual)

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Observation:
    path: Path
    timestamp: float
    image: np.ndarray


def read_sequence(folder: Path, source_fps: float, sample_fps: float = 3):
    """Stream images at the first available frame on or after each sample time."""
    if not all(isfinite(rate) and rate > 0 for rate in (source_fps, sample_fps)):
        raise ValueError("Frame rates must be positive and finite")
    paths = sorted(p for p in folder.iterdir() if p.is_file()
                   and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not paths:
        raise ValueError(f"No JPEG or PNG images in {folder}")
    sample = 0
    for index, path in enumerate(paths):
        timestamp = index / source_fps
        if timestamp < sample / sample_fps:
            continue
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Cannot decode {path}")
        yield Observation(path, timestamp, image)
        sample += 1

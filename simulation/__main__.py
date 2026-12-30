"""Generate a deterministic scrolling texture for the offline smoke test."""
import argparse
from pathlib import Path

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    folder = parser.parse_args().output
    folder.mkdir(parents=True, exist_ok=False)
    texture = np.random.default_rng(42).integers(256, size=(360, 700), dtype=np.uint8)
    for index in range(21):
        offset = 2 * index
        path = folder / f"{index:04}.png"
        if not cv2.imwrite(str(path), texture[:, offset:offset + 640]):
            raise OSError(f"Cannot write {path}")


if __name__ == "__main__":
    main()

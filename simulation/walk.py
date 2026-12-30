"""Synthetic reference and visit for graph tests. Each letter is a texture."""
import argparse
from pathlib import Path

import cv2
import numpy as np


def sequences():
    rng = np.random.default_rng(108)
    images = {key: rng.integers(256, size=(240, 320), dtype=np.uint8) for key in "ABCDE"}
    reference = []
    for key in "ABC-D-E":
        if key == "-":
            reference.append(np.zeros_like(images["A"]))
        else:
            reference.extend([images[key], np.roll(images[key], 3, axis=1)])
    return reference, [images[key] for key in "ABCBDEA"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    folder = parser.parse_args().output
    folder.mkdir(parents=True, exist_ok=False)
    for name, sequence in zip(("reference", "visit"), sequences()):
        directory = folder / name
        directory.mkdir()
        for i, image in enumerate(sequence):
            path = directory / f"{i:04}.png"
            if not cv2.imwrite(str(path), image):
                raise OSError(f"Cannot write {path}")


if __name__ == "__main__":
    main()

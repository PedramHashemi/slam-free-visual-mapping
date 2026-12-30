"""Small deterministic visual stress cases with explicit reference frame labels."""
import cv2
import numpy as np


def write_images(folder, images):
    folder.mkdir()
    for i, image in enumerate(images):
        path = folder / f"{i:06}.png"
        if not cv2.imwrite(str(path), image):
            raise OSError(f"Cannot write {path}")


def generate(folder):
    folder.mkdir()
    rng = np.random.default_rng(606)
    shape = (240, 320)
    blank = np.zeros(shape, np.uint8)

    def texture():
        return rng.integers(256, size=shape, dtype=np.uint8)

    def corridor(wall):
        # Perspective wall panels around a common vanishing point.
        view = np.full(shape, 105, np.uint8)
        src = np.float32([[0, 0], [319, 0], [319, 239], [0, 239]])
        for x, inner in ((0, 132), (319, 188)):
            dst = np.float32([[x, 0], [inner, 95], [inner, 145], [x, 239]])
            transform = cv2.getPerspectiveTransform(src, dst)
            cv2.warpPerspective(wall, transform, (320, 240), dst=view,
                                borderMode=cv2.BORDER_TRANSPARENT)
        return view

    a, b, c, d = [corridor(texture()) for _ in range(4)]
    twin = corridor(texture())
    tile = rng.integers(256, size=(40, 40), dtype=np.uint8)
    repeated = np.tile(tile, (6, 8))
    # Two distinct places have the same wallpaper and different central panels.
    panels = []
    for _ in range(2):
        panel = repeated.copy()
        panel[60:180, 95:225] = texture()[60:180, 95:225]
        panels.append(panel)
    reference = []
    for view in (a, b, c, d, twin, twin, *panels):
        reference.extend([view, np.roll(view, 3, axis=1), blank])
    write_images(folder / "reference", reference)

    cases = {}

    def add(name, images, labels):
        write_images(folder / name, images)
        cases[name] = labels

    add("loop", [a, b, c, d, a], [0, 3, 6, 9, 0])
    add("reverse", [d, c, b, a], [9, 6, 3, 0])
    add("identical_corridors", [twin, np.roll(twin, 2, axis=1)], ["ambiguous"] * 2)
    add("repeated_texture", panels, [18, 21])
    add("low_texture", [np.full(shape, i, np.uint8) for i in (70, 165)], ["unknown"] * 2)
    add("illumination", [cv2.convertScaleAbs(a, alpha=k, beta=10)
                         for k in (.85, .55, .25)], [0] * 3)
    moving = []
    patch = texture()[:120, :85]
    for x in (35, 115, 195):
        view = b.copy()
        view[60:180, x:x+85] = patch
        moving.append(view)
    add("dynamic_object", moving, [3] * 3)
    partial = c.copy()
    partial[:, :150] = 0
    add("occlusion", [c, partial, blank, c], [6, 6, "unknown", 6])
    add("novel", [corridor(texture())], ["unknown"])
    return cases

"""The five copy transforms used to plant leaks (T14) and to test the twin search (T12, T20).

Each takes a PIL image and a numpy Generator and returns a new PIL image of the
same mode. Parameter ranges are the plan's: JPEG quality 60-90, resize to
0.5-0.8 of the side, crop 5-15% of each side's length, horizontal flip,
Gaussian pixel noise with standard deviation 5 (on the 0-255 scale).
A resized copy keeps its smaller size; a cropped copy is scaled back to the
original size, as a crop-and-resize augmentation would be.
"""
import io

import numpy as np
from PIL import Image


def jpeg(im, rng):
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=int(rng.integers(60, 91)))
    buf.seek(0)
    with Image.open(buf) as out:
        out.load()
        return out.convert(im.mode)


def resize(im, rng):
    f = rng.uniform(0.5, 0.8)
    return im.resize((max(1, round(im.width * f)), max(1, round(im.height * f))), Image.BILINEAR)


def crop(im, rng):
    f = rng.uniform(0.05, 0.15)  # fraction of each side removed, split at random between the two edges
    dw, dh = round(im.width * f), round(im.height * f)
    left, top = int(rng.integers(0, dw + 1)), int(rng.integers(0, dh + 1))
    box = (left, top, im.width - (dw - left), im.height - (dh - top))
    return im.crop(box).resize(im.size, Image.BILINEAR)


def flip(im, rng):
    return im.transpose(Image.FLIP_LEFT_RIGHT)


def noise(im, rng, sd=5.0):
    a = np.asarray(im, np.float32)
    return Image.fromarray(np.clip(np.round(a + rng.normal(0, sd, a.shape)), 0, 255).astype(np.uint8), im.mode)


TRANSFORMS = {"jpeg": jpeg, "resize": resize, "crop": crop, "flip": flip, "noise": noise}

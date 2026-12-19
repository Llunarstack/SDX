"""RGB channel shift glitch."""

from __future__ import annotations

import numpy as np
from PIL import Image


def rgb_shift(image: Image.Image, *, dx: int = 3, dy: int = 0) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
    h, w = arr.shape[:2]
    out = arr.copy()
    out[..., 0] = np.roll(np.roll(arr[..., 0], dx, axis=1), dy, axis=0)
    out[..., 2] = np.roll(np.roll(arr[..., 2], -dx, axis=1), -dy, axis=0)
    return Image.fromarray(out, mode="RGB")

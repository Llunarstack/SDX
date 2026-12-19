"""Apply a simple heat LUT to a grayscale field."""

from __future__ import annotations

import numpy as np
from PIL import Image


def heat_lut(gray: Image.Image) -> Image.Image:
    g = np.asarray(gray.convert("L"), dtype=np.float32)
    r = np.clip(g * 2.5, 0, 255)
    gg = np.clip(g * 2.5 - 255, 0, 255)
    b = np.clip(g * 2.5 - 510, 0, 255)
    rgb = np.stack([r, gg, b], axis=-1).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")

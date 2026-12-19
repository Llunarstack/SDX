"""Posterize by reducing bits per channel."""

from __future__ import annotations

import numpy as np
from PIL import Image


def posterize(image: Image.Image, *, bits: int = 4) -> Image.Image:
    b = max(1, min(8, int(bits)))
    shift = 8 - b
    arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
    out = (arr >> shift) << shift
    return Image.fromarray(out, mode="RGB")

"""Posterize RGB to given bit depth (1..8)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def posterize_bits(image: Image.Image, bits: int = 4) -> Image.Image:
    b = max(1, min(8, int(bits)))
    arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
    shift = 8 - b
    out = ((arr >> shift) << shift).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")

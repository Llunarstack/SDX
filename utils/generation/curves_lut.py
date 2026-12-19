"""Apply a 1D tone curve LUT (256 entries) to an image."""

from __future__ import annotations

import numpy as np
from PIL import Image


def curves_lut(image: Image.Image, lut: np.ndarray | list[int]) -> Image.Image:
    table = np.asarray(lut, dtype=np.uint8).reshape(-1)
    if table.size != 256:
        raise ValueError("lut must have 256 entries")
    arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
    return Image.fromarray(table[arr], mode="RGB")

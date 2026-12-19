"""Shannon entropy of 8-bit luma histogram (bits)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def entropy_luma(image: Image.Image) -> float:
    gray = np.asarray(image.convert("L"), dtype=np.uint8).reshape(-1)
    if gray.size == 0:
        return 0.0
    counts = np.bincount(gray, minlength=256).astype(np.float64)
    p = counts[counts > 0] / float(gray.size)
    return float(-np.sum(p * np.log2(p)))

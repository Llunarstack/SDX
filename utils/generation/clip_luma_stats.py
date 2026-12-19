"""Fraction of luma pixels at 0 or 255."""

from __future__ import annotations

import numpy as np
from PIL import Image


def clip_luma_stats(image: Image.Image) -> tuple[float, float]:
    gray = np.asarray(image.convert("L"), dtype=np.uint8).reshape(-1)
    if gray.size == 0:
        return 0.0, 0.0
    n = float(gray.size)
    return float(np.sum(gray == 0)) / n, float(np.sum(gray == 255)) / n

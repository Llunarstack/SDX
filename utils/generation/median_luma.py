"""Median luminance."""

from __future__ import annotations

import numpy as np
from PIL import Image


def median_luma(image: Image.Image) -> float:
    gray = np.asarray(image.convert("L"), dtype=np.float32).reshape(-1)
    if gray.size == 0:
        return 0.0
    return float(np.median(gray))

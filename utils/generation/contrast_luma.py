"""Michelson contrast from luma min/max."""

from __future__ import annotations

import numpy as np
from PIL import Image


def contrast_luma(image: Image.Image) -> float:
    gray = np.asarray(image.convert("L"), dtype=np.float32).reshape(-1)
    if gray.size == 0:
        return 0.0
    lo = float(np.min(gray))
    hi = float(np.max(gray))
    den = hi + lo
    if den <= 0.0:
        return 0.0
    return (hi - lo) / den

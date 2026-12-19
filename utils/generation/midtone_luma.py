"""Mean of luma values between low/high percentiles."""

from __future__ import annotations

import numpy as np
from PIL import Image


def midtone_luma(image: Image.Image, lo: float = 25.0, hi: float = 75.0) -> float:
    gray = np.asarray(image.convert("L"), dtype=np.float32).reshape(-1)
    if gray.size == 0:
        return 0.0
    a, b = np.percentile(gray, [float(lo), float(hi)])
    mask = (gray >= a) & (gray <= b)
    if not np.any(mask):
        return float(np.mean(gray))
    return float(np.mean(gray[mask]))

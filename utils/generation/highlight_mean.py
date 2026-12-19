"""Mean luma of pixels above a threshold."""

from __future__ import annotations

import numpy as np
from PIL import Image


def highlight_mean(image: Image.Image, threshold: float = 200.0) -> float:
    gray = np.asarray(image.convert("L"), dtype=np.float32).reshape(-1)
    if gray.size == 0:
        return 0.0
    mask = gray >= float(threshold)
    if not np.any(mask):
        return 0.0
    return float(np.mean(gray[mask]))

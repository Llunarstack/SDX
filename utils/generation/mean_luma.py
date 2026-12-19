"""Mean luminance 0–255."""

from __future__ import annotations

import numpy as np
from PIL import Image


def mean_luma(image: Image.Image) -> float:
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    return float(np.mean(gray))

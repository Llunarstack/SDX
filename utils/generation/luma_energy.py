"""Sum of squared normalized luma ( /255 )."""

from __future__ import annotations

import numpy as np
from PIL import Image


def luma_energy(image: Image.Image) -> float:
    gray = np.asarray(image.convert("L"), dtype=np.float64).reshape(-1) / 255.0
    if gray.size == 0:
        return 0.0
    return float(np.sum(gray * gray))

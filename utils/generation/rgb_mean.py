"""Per-channel mean of RGB image."""

from __future__ import annotations

import numpy as np
from PIL import Image


def rgb_mean(image: Image.Image) -> tuple[float, float, float]:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    means = arr.reshape(-1, 3).mean(axis=0)
    return float(means[0]), float(means[1]), float(means[2])

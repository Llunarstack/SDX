"""Per-channel std of RGB image."""

from __future__ import annotations

import numpy as np
from PIL import Image


def rgb_std(image: Image.Image) -> tuple[float, float, float]:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    stds = arr.reshape(-1, 3).std(axis=0)
    return float(stds[0]), float(stds[1]), float(stds[2])

"""Solarize RGB: invert pixels above threshold."""

from __future__ import annotations

import numpy as np
from PIL import Image


def solarize_rgb(image: Image.Image, threshold: int = 128) -> Image.Image:
    thr = max(0, min(255, int(threshold)))
    arr = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    mask = arr > thr
    arr[mask] = 255 - arr[mask]
    return Image.fromarray(arr, mode="RGB")

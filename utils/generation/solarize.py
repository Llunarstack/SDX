"""Solarize: invert pixels above a threshold."""

from __future__ import annotations

import numpy as np
from PIL import Image


def solarize(image: Image.Image, *, threshold: int = 128) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
    out = arr.copy()
    mask = arr >= int(threshold)
    out[mask] = 255 - arr[mask]
    return Image.fromarray(out, mode="RGB")

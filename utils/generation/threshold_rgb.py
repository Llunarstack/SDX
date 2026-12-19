"""Hard threshold RGB to black/white per channel."""

from __future__ import annotations

import numpy as np
from PIL import Image


def threshold_rgb(image: Image.Image, threshold: int = 128) -> Image.Image:
    thr = max(0, min(255, int(threshold)))
    arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
    out = np.where(arr >= thr, 255, 0).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")

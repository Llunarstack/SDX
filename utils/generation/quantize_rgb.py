"""Quantize RGB to n levels per channel (n>=2)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def quantize_rgb(image: Image.Image, levels: int = 8) -> Image.Image:
    n = max(2, int(levels))
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    q = np.round(arr / 255.0 * (n - 1)) / float(n - 1) * 255.0
    return Image.fromarray(np.clip(q + 0.5, 0, 255).astype(np.uint8), mode="RGB")

"""CRT scanline overlay."""

from __future__ import annotations

import numpy as np
from PIL import Image


def crt_scanlines(image: Image.Image, *, strength: float = 0.25, period: int = 2) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    h = arr.shape[0]
    period = max(1, int(period))
    for y in range(0, h, period):
        arr[y] *= 1.0 - strength
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")

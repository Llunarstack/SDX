"""Simple mosaic by averaging blocks."""

from __future__ import annotations

import numpy as np
from PIL import Image


def mosaic_tiles(image: Image.Image, *, tile: int = 8) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]
    t = max(1, int(tile))
    out = arr.copy()
    for y in range(0, h, t):
        for x in range(0, w, t):
            block = arr[y : y + t, x : x + t]
            mean = block.mean(axis=(0, 1))
            out[y : y + t, x : x + t] = mean
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")

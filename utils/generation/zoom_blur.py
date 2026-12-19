"""Radial zoom blur."""

from __future__ import annotations

import numpy as np
from PIL import Image


def zoom_blur(image: Image.Image, *, strength: float = 0.08, samples: int = 8) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    acc = np.zeros_like(arr)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for i in range(samples):
        scale = 1.0 + strength * (i / max(1, samples - 1))
        sx = np.clip((cx + (xx - cx) / scale).astype(np.int32), 0, w - 1)
        sy = np.clip((cy + (yy - cy) / scale).astype(np.int32), 0, h - 1)
        acc += arr[sy, sx]
    acc /= float(samples)
    return Image.fromarray(np.clip(acc, 0, 255).astype(np.uint8), mode="RGB")

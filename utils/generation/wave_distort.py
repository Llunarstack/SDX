"""Sine-wave horizontal distortion."""

from __future__ import annotations

import numpy as np
from PIL import Image


def wave_distort(image: Image.Image, *, amplitude: float = 6.0, period: float = 32.0) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
    h, w = arr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    shift = (amplitude * np.sin(2 * np.pi * yy / max(1.0, period))).astype(np.int32)
    sx = np.clip((xx + shift).astype(np.int32), 0, w - 1)
    sy = np.clip(yy.astype(np.int32), 0, h - 1)
    return Image.fromarray(arr[sy, sx], mode="RGB")

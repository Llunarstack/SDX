"""Reflect-pad an image on all sides (true mirror pad)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def reflect_pad(img: Image.Image, *, pad: int) -> Image.Image:
    if pad < 0:
        raise ValueError("pad must be >= 0")
    if pad == 0:
        return img.copy()
    arr = np.asarray(img)
    padded = np.pad(
        arr, ((pad, pad), (pad, pad), (0, 0)) if arr.ndim == 3 else ((pad, pad), (pad, pad)), mode="reflect"
    )
    return Image.fromarray(padded, mode=img.mode)

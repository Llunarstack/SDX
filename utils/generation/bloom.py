"""Cheap bloom: blur bright regions and screen onto base."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter


def bloom(
    image: Image.Image,
    *,
    threshold: int = 200,
    radius: float = 4.0,
    amount: float = 0.6,
) -> Image.Image:
    img = image.convert("RGB")
    arr = np.asarray(img, dtype=np.float32)
    lum = arr.max(axis=-1)
    mask = (lum >= float(threshold)).astype(np.float32)[..., None]
    bright = Image.fromarray(np.clip(arr * mask, 0, 255).astype(np.uint8), mode="RGB")
    glow = bright.filter(ImageFilter.GaussianBlur(radius=float(radius)))
    g = np.asarray(glow, dtype=np.float32)
    # Screen blend of glow onto base
    out = 255.0 - (255.0 - arr) * (255.0 - g * float(amount)) / 255.0
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")

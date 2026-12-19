"""Neon glow: extract brights, blur, screen."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter


def neon_glow(
    image: Image.Image,
    *,
    threshold: int = 180,
    radius: float = 3.0,
    amount: float = 0.85,
) -> Image.Image:
    img = image.convert("RGB")
    arr = np.asarray(img, dtype=np.float32)
    lum = arr.max(axis=-1)
    mask = (lum >= float(threshold)).astype(np.float32)[..., None]
    neon = Image.fromarray(np.clip(arr * mask, 0, 255).astype(np.uint8))
    glow = neon.filter(ImageFilter.GaussianBlur(radius=float(radius)))
    g = np.asarray(glow, dtype=np.float32) * float(amount)
    out = 255.0 - (255.0 - arr) * (255.0 - g) / 255.0
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")

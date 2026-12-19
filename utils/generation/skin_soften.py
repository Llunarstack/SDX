"""Gentle skin soften proxy: bilateral-ish blur of mid luma (not a beauty product)."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter


def skin_soften(image: Image.Image, *, amount: float = 0.35, radius: float = 2.0) -> Image.Image:
    base = image.convert("RGB")
    soft = base.filter(ImageFilter.GaussianBlur(radius=max(0.5, radius)))
    a = np.asarray(base, dtype=np.float32)
    b = np.asarray(soft, dtype=np.float32)
    luma = a.mean(axis=2)
    # Midtones mask
    mask = np.clip(1.0 - np.abs(luma - 140.0) / 90.0, 0.0, 1.0)[..., None] * amount
    out = a * (1 - mask) + b * mask
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")

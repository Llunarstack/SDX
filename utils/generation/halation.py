"""Analog-ish halation: bloom bright regions into neighbors."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter


def halation(image: Image.Image, *, threshold: float = 0.75, amount: float = 0.35, radius: float = 4.0) -> Image.Image:
    base = image.convert("RGB")
    arr = np.asarray(base, dtype=np.float32) / 255.0
    luma = arr.mean(axis=2)
    bright = np.clip((luma - threshold) / max(1e-6, 1.0 - threshold), 0, 1)
    glow = Image.fromarray((bright * 255).astype(np.uint8), mode="L").filter(
        ImageFilter.GaussianBlur(radius=max(0.5, radius))
    )
    g = np.asarray(glow, dtype=np.float32)[..., None] / 255.0
    # Warm bloom
    bloom = g * np.array([1.0, 0.85, 0.7], dtype=np.float32) * amount
    out = np.clip(arr + bloom, 0, 1)
    return Image.fromarray((out * 255).astype(np.uint8), mode="RGB")

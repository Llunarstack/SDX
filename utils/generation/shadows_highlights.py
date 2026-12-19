"""Lift shadows / roll highlights independently."""

from __future__ import annotations

import numpy as np
from PIL import Image


def shadows_highlights(
    image: Image.Image,
    *,
    shadows: float = 0.2,
    highlights: float = -0.1,
) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    lum = arr.mean(axis=-1, keepdims=True)
    # Smooth masks
    sh = np.clip(1.0 - lum * 2.0, 0, 1)  # stronger in darks
    hi = np.clip(lum * 2.0 - 1.0, 0, 1)  # stronger in brights
    out = arr + float(shadows) * sh * (1.0 - arr) + float(highlights) * hi * arr
    return Image.fromarray(np.clip(out * 255.0, 0, 255).astype(np.uint8), mode="RGB")

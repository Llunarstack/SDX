"""Split toning: tint shadows and highlights separately."""

from __future__ import annotations

import numpy as np
from PIL import Image


def split_tone(
    image: Image.Image,
    *,
    shadow: tuple[int, int, int] = (20, 40, 80),
    highlight: tuple[int, int, int] = (255, 220, 180),
    amount: float = 0.35,
) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    a = float(min(1.0, max(0.0, amount)))
    lum = arr.mean(axis=-1, keepdims=True)
    s = np.asarray(shadow, dtype=np.float32) / 255.0
    h = np.asarray(highlight, dtype=np.float32) / 255.0
    tint = s * (1.0 - lum) + h * lum
    out = arr * (1 - a) + tint * a
    return Image.fromarray(np.clip(out * 255.0, 0, 255).astype(np.uint8), mode="RGB")

"""Clarity: local contrast via unsharp on luminance midtones."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter


def clarity(image: Image.Image, *, amount: float = 0.6, radius: float = 8.0) -> Image.Image:
    img = image.convert("RGB")
    blur = img.filter(ImageFilter.GaussianBlur(radius=float(radius)))
    a = np.asarray(img, dtype=np.float32)
    b = np.asarray(blur, dtype=np.float32)
    diff = a - b
    # Emphasize midtones
    lum = a.mean(axis=-1, keepdims=True) / 255.0
    mid = 1.0 - np.abs(lum - 0.5) * 2.0
    out = a + float(amount) * diff * mid
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")

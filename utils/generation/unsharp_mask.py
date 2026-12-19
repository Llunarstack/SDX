"""Unsharp mask sharpening via Gaussian blur difference."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter


def unsharp_mask(
    image: Image.Image,
    *,
    radius: float = 2.0,
    amount: float = 1.5,
    threshold: int = 0,
) -> Image.Image:
    img = image.convert("RGB")
    blur = img.filter(ImageFilter.GaussianBlur(radius=float(radius)))
    src = np.asarray(img, dtype=np.float32)
    soft = np.asarray(blur, dtype=np.float32)
    diff = src - soft
    if threshold > 0:
        mask = np.abs(diff) >= float(threshold)
        diff = np.where(mask, diff, 0.0)
    out = src + float(amount) * diff
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")

"""Unsharp mask for finishing / immune recovery previews."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter


def unsharp_mask(image: Image.Image, *, radius: float = 1.5, amount: float = 1.0, threshold: int = 0) -> Image.Image:
    base = image.convert("RGB")
    blur = base.filter(ImageFilter.GaussianBlur(radius=max(0.1, radius)))
    a = np.asarray(base, dtype=np.float32)
    b = np.asarray(blur, dtype=np.float32)
    diff = a - b
    if threshold > 0:
        mask = (np.abs(diff).mean(axis=2) >= threshold)[..., None]
        diff = diff * mask
    out = np.clip(a + amount * diff, 0, 255)
    return Image.fromarray(out.astype(np.uint8), mode="RGB")

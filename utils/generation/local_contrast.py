"""Local contrast (simplified CLAHE-like via blur residual)."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter


def local_contrast(image: Image.Image, *, radius: float = 8.0, amount: float = 0.6) -> Image.Image:
    base = image.convert("RGB")
    blur = base.filter(ImageFilter.GaussianBlur(radius=max(0.5, radius)))
    a = np.asarray(base, dtype=np.float32)
    b = np.asarray(blur, dtype=np.float32)
    out = np.clip(b + (a - b) * (1.0 + amount), 0, 255)
    return Image.fromarray(out.astype(np.uint8), mode="RGB")

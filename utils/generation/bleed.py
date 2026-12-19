"""Ink / paint bleed simulation for brushstroke DNA previews (CPU, not a physics solver)."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter


def ink_bleed(image: Image.Image, *, radius: float = 1.5, mix: float = 0.35) -> Image.Image:
    base = image.convert("RGB")
    soft = base.filter(ImageFilter.GaussianBlur(radius=max(0.1, radius)))
    a = np.asarray(base, dtype=np.float32)
    b = np.asarray(soft, dtype=np.float32)
    out = np.clip(a * (1 - mix) + b * mix, 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")

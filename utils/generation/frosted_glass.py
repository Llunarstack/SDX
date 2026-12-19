"""Frosted glass: heavy blur + light noise + slight desat."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

from utils.generation.grain import add_grain


def frosted_glass(image: Image.Image, *, radius: float = 6.0, mix: float = 0.85) -> Image.Image:
    base = image.convert("RGB")
    soft = base.filter(ImageFilter.GaussianBlur(radius=max(0.5, radius)))
    a = np.asarray(base, dtype=np.float32)
    b = np.asarray(soft, dtype=np.float32)
    # desat soft
    gray = b.mean(axis=2, keepdims=True)
    b = b * 0.35 + gray * 0.65
    out = a * (1 - mix) + b * mix
    img = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")
    return add_grain(img, amount=0.03, seed=7)

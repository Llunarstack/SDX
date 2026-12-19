"""Bleach-bypass look: desaturate + contrast punch."""

from __future__ import annotations

import numpy as np
from PIL import Image


def bleach_bypass(image: Image.Image, *, amount: float = 0.65) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    a = float(min(1.0, max(0.0, amount)))
    gray = arr.mean(axis=-1, keepdims=True)
    mixed = arr * (1 - a) + gray * a
    # Contrast around mid-gray
    out = (mixed - 128.0) * (1.0 + 0.35 * a) + 128.0
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")

"""Vibrance: boost low-saturation colors more than already vivid ones."""

from __future__ import annotations

import numpy as np
from PIL import Image


def vibrance(image: Image.Image, *, amount: float = 0.4) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    a = float(amount)
    mx = arr.max(axis=-1, keepdims=True)
    mn = arr.min(axis=-1, keepdims=True)
    sat = np.where(mx > 1e-6, (mx - mn) / mx, 0.0)
    # Less boost when already saturated
    boost = a * (1.0 - sat)
    mean = arr.mean(axis=-1, keepdims=True)
    out = mean + (arr - mean) * (1.0 + boost)
    return Image.fromarray(np.clip(out * 255.0, 0, 255).astype(np.uint8), mode="RGB")

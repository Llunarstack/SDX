"""Simple dehaze: dark-channel inspired contrast lift."""

from __future__ import annotations

import numpy as np
from PIL import Image


def dehaze(image: Image.Image, *, amount: float = 0.45) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    a = float(min(1.0, max(0.0, amount)))
    dark = arr.min(axis=-1, keepdims=True)
    # Estimate airlight as bright percentile of dark channel
    air = float(np.percentile(dark, 95))
    t = 1.0 - a * (dark / max(air, 1.0))
    t = np.clip(t, 0.2, 1.0)
    out = (arr - air) / t + air
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")

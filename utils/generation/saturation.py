"""Global saturation multiply around luminance."""

from __future__ import annotations

import numpy as np
from PIL import Image


def saturation(image: Image.Image, *, amount: float = 1.25) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    lum = arr.mean(axis=-1, keepdims=True)
    out = lum + (arr - lum) * float(amount)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")

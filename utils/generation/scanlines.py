"""CRT-style horizontal scanline overlay."""

from __future__ import annotations

import numpy as np
from PIL import Image


def scanlines(image: Image.Image, *, strength: float = 0.35, period: int = 2) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    p = max(1, int(period))
    s = float(min(1.0, max(0.0, strength)))
    mask = (np.arange(arr.shape[0]) % p == 0).astype(np.float32)[:, None, None]
    out = arr * (1.0 - s * mask)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")

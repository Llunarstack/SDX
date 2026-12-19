"""Auto levels: stretch each channel to full 0–255 range."""

from __future__ import annotations

import numpy as np
from PIL import Image


def auto_levels(image: Image.Image, *, eps: float = 1.0) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    out = np.empty_like(arr)
    for c in range(3):
        ch = arr[..., c]
        lo = float(ch.min())
        hi = float(ch.max())
        if hi - lo < eps:
            out[..., c] = ch
        else:
            out[..., c] = (ch - lo) * (255.0 / (hi - lo))
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")

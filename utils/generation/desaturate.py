"""Partial desaturation toward grayscale."""

from __future__ import annotations

import numpy as np
from PIL import Image


def desaturate(img: Image.Image, *, amount: float = 1.0) -> Image.Image:
    """``amount`` in [0,1]: 0=original, 1=full grayscale."""
    amount = float(min(1.0, max(0.0, amount)))
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    gray = (0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2])[..., None]
    out = arr * (1.0 - amount) + gray * amount
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")

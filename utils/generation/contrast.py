"""Simple contrast around mid-gray."""

from __future__ import annotations

import numpy as np
from PIL import Image


def contrast(image: Image.Image, *, amount: float = 1.2) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    out = (arr - 128.0) * float(amount) + 128.0
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")

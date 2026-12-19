"""Add/subtract brightness (offset)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def brightness(image: Image.Image, *, amount: float = 0.0) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    return Image.fromarray(np.clip(arr + float(amount), 0, 255).astype(np.uint8), mode="RGB")

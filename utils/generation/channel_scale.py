"""Scale RGB channels by independent gains."""

from __future__ import annotations

import numpy as np
from PIL import Image


def channel_scale(
    image: Image.Image,
    *,
    r: float = 1.0,
    g: float = 1.0,
    b: float = 1.0,
) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    gains = np.array([r, g, b], dtype=np.float32)
    out = arr * gains[None, None, :]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")

"""Map grayscale luminance onto two colors."""

from __future__ import annotations

import numpy as np
from PIL import Image


def duotone(
    image: Image.Image,
    *,
    shadow: tuple[int, int, int] = (20, 20, 80),
    highlight: tuple[int, int, int] = (240, 220, 180),
) -> Image.Image:
    gray = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    s = np.asarray(shadow, dtype=np.float32)
    h = np.asarray(highlight, dtype=np.float32)
    out = s[None, None, :] * (1.0 - gray[..., None]) + h[None, None, :] * gray[..., None]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")

"""Multiply existing alpha by a factor."""

from __future__ import annotations

import numpy as np
from PIL import Image


def multiply_alpha(image: Image.Image, factor: float) -> Image.Image:
    rgba = np.asarray(image.convert("RGBA"), dtype=np.float32)
    rgba[..., 3] = np.clip(rgba[..., 3] * float(factor), 0, 255)
    return Image.fromarray(rgba.astype(np.uint8), mode="RGBA")

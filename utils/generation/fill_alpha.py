"""Set alpha channel to a constant."""

from __future__ import annotations

import numpy as np
from PIL import Image


def fill_alpha(image: Image.Image, alpha: int = 255) -> Image.Image:
    rgba = np.asarray(image.convert("RGBA"), dtype=np.uint8).copy()
    rgba[..., 3] = int(max(0, min(255, alpha)))
    return Image.fromarray(rgba, mode="RGBA")

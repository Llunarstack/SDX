"""Invert RGB channels (255 - c)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def invert_rgb(image: Image.Image) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
    return Image.fromarray(255 - arr, mode="RGB")

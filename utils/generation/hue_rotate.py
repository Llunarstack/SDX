"""Rotate hue in HSV space by degrees."""

from __future__ import annotations

import numpy as np
from PIL import Image


def hue_rotate(image: Image.Image, *, degrees: float = 30.0) -> Image.Image:
    hsv = np.asarray(image.convert("HSV"), dtype=np.int16)
    shift = int(round(float(degrees) / 360.0 * 255.0)) % 256
    hsv[..., 0] = (hsv[..., 0] + shift) % 256
    return Image.fromarray(hsv.astype(np.uint8), mode="HSV").convert("RGB")

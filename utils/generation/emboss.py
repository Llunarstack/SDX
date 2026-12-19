"""Simple emboss kernel convolution."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter


def emboss(image: Image.Image) -> Image.Image:
    img = image.convert("RGB")
    # Pillow emboss produces L; blend back toward original for RGB look
    e = img.filter(ImageFilter.EMBOSS).convert("RGB")
    arr = np.asarray(e, dtype=np.float32)
    # Normalize toward mid-gray range already typical of emboss
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")

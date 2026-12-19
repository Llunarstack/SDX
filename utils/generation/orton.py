"""Orton effect: screen soft blur over sharp base."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter


def orton(image: Image.Image, *, radius: float = 4.0, amount: float = 0.55) -> Image.Image:
    img = image.convert("RGB")
    soft = img.filter(ImageFilter.GaussianBlur(radius=float(radius)))
    a = np.asarray(img, dtype=np.float32)
    b = np.asarray(soft, dtype=np.float32)
    # Screen
    screened = 255.0 - (255.0 - a) * (255.0 - b) / 255.0
    out = a * (1 - float(amount)) + screened * float(amount)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")

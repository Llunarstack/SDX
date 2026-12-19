"""Pencil sketch via edges on inverted grayscale."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter, ImageOps


def pencil_sketch(image: Image.Image) -> Image.Image:
    gray = image.convert("L")
    inv = ImageOps.invert(gray)
    blur = inv.filter(ImageFilter.GaussianBlur(radius=2.5))
    g = np.asarray(gray, dtype=np.float32)
    b = np.asarray(blur, dtype=np.float32)
    # Color dodge: min(255, g * 255 / (255-b))
    denom = np.maximum(255.0 - b, 1.0)
    sketch = np.clip(g * 255.0 / denom, 0, 255)
    return Image.fromarray(sketch.astype(np.uint8), mode="L").convert("RGB")

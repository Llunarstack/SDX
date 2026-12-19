"""Simple cartoon look: bilateral-ish median + edges."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter, ImageOps


def cartoonize(image: Image.Image, *, levels: int = 8) -> Image.Image:
    img = image.convert("RGB")
    soft = img.filter(ImageFilter.MedianFilter(size=5))
    arr = np.asarray(soft, dtype=np.float32)
    bins = max(2, int(levels))
    q = np.floor(arr / 255.0 * (bins - 1) + 1e-6) * (255.0 / (bins - 1))
    flat = Image.fromarray(np.clip(q, 0, 255).astype(np.uint8), mode="RGB")
    edges = ImageOps.invert(img.convert("L").filter(ImageFilter.FIND_EDGES))
    edges = edges.point(lambda p: 0 if p < 200 else 255)
    return Image.composite(flat, Image.new("RGB", img.size, (0, 0, 0)), edges)

"""Cheap watercolor: median + edge darken."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter


def watercolor(image: Image.Image) -> Image.Image:
    img = image.convert("RGB")
    soft = img.filter(ImageFilter.MedianFilter(size=5))
    edges = img.convert("L").filter(ImageFilter.FIND_EDGES)
    e = np.asarray(edges, dtype=np.float32) / 255.0
    arr = np.asarray(soft, dtype=np.float32)
    out = arr * (1.0 - 0.55 * e[..., None])
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")

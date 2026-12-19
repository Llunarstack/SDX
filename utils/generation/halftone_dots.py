"""Simple ordered-dot halftone approximation."""

from __future__ import annotations

import numpy as np
from PIL import Image


def halftone_dots(image: Image.Image, *, cell: int = 6) -> Image.Image:
    gray = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    h, w = gray.shape
    c = max(2, int(cell))
    out = np.zeros((h, w), dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    cx = (xx % c) - (c - 1) / 2.0
    cy = (yy % c) - (c - 1) / 2.0
    dist = np.sqrt(cx * cx + cy * cy)
    radius = gray * (c * 0.5 * 0.9)
    out = np.where(dist <= radius, 1.0, 0.0)
    return Image.fromarray((out * 255).astype(np.uint8), mode="L").convert("RGB")

"""Cheap oil-paint approximation via local mode quantization."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter


def oil_paint(image: Image.Image, *, radius: int = 3, levels: int = 16) -> Image.Image:
    img = image.convert("RGB")
    # Median + posterize-ish path approximates painterly blobs without a heavy CV stack.
    med = img.filter(ImageFilter.MedianFilter(size=max(3, int(radius) * 2 + 1)))
    arr = np.asarray(med, dtype=np.float32)
    bins = max(2, int(levels))
    q = np.floor(arr / 255.0 * (bins - 1) + 1e-6) * (255.0 / (bins - 1))
    return Image.fromarray(np.clip(q, 0, 255).astype(np.uint8), mode="RGB")

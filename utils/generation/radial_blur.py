"""Cheap radial zoom blur by averaging scaled copies."""

from __future__ import annotations

import numpy as np
from PIL import Image


def radial_blur(image: Image.Image, *, amount: float = 0.08, samples: int = 8) -> Image.Image:
    img = image.convert("RGB")
    n = max(2, int(samples))
    acc = np.zeros((*img.size[::-1], 3), dtype=np.float32)
    w, h = img.size
    for i in range(n):
        t = i / (n - 1)
        scale = 1.0 + float(amount) * t
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        scaled = img.resize((nw, nh), Image.Resampling.BILINEAR)
        left = (nw - w) // 2
        top = (nh - h) // 2
        cropped = scaled.crop((left, top, left + w, top + h))
        acc += np.asarray(cropped, dtype=np.float32)
    acc /= float(n)
    return Image.fromarray(np.clip(acc, 0, 255).astype(np.uint8), mode="RGB")

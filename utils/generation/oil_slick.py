"""Iridescent oil-slick shift based on luminance."""

from __future__ import annotations

import numpy as np
from PIL import Image


def oil_slick(image: Image.Image, *, amount: float = 0.4) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    a = float(min(1.0, max(0.0, amount)))
    lum = arr.mean(axis=-1)
    phase = lum * 6.28318
    shift = np.stack([np.sin(phase), np.sin(phase + 2.094), np.sin(phase + 4.189)], axis=-1)
    out = np.clip(arr + a * 0.25 * shift, 0, 1) * 255.0
    return Image.fromarray(out.astype(np.uint8), mode="RGB")

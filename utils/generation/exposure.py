"""Exposure stop adjustment (multiplicative)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def exposure(image: Image.Image, *, stops: float = 0.0) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    gain = 2.0 ** float(stops)
    return Image.fromarray(np.clip(arr * gain, 0, 255).astype(np.uint8), mode="RGB")

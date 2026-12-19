"""Cross-process color shift (green shadows / magenta highlights)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def cross_process(image: Image.Image, *, amount: float = 0.35) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    a = float(min(1.0, max(0.0, amount)))
    # Shadows toward green-cyan, highlights toward magenta-yellow
    lum = arr.mean(axis=-1, keepdims=True)
    shadow = np.array([0.0, 0.15, 0.1], dtype=np.float32) * a * (1.0 - lum)
    highlight = np.array([0.12, 0.0, 0.08], dtype=np.float32) * a * lum
    out = np.clip(arr + shadow + highlight, 0, 1) * 255.0
    return Image.fromarray(out.astype(np.uint8), mode="RGB")

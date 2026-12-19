"""Technicolor-ish look: boost primaries, crush mids slightly."""

from __future__ import annotations

import numpy as np
from PIL import Image


def technicolor(image: Image.Image, *, amount: float = 0.45) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    a = float(min(1.0, max(0.0, amount)))
    # Push channels apart from mean
    mean = arr.mean(axis=-1, keepdims=True)
    vivid = mean + (arr - mean) * (1.0 + 1.2 * a)
    # Slight S-curve
    vivid = np.clip(vivid, 0, 1)
    vivid = 0.5 + np.sin((vivid - 0.5) * np.pi) * 0.5 * (0.3 * a) + vivid * (1 - 0.3 * a)
    return Image.fromarray(np.clip(vivid * 255.0, 0, 255).astype(np.uint8), mode="RGB")

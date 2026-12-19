"""ISO-style luminance noise with optional chroma noise."""

from __future__ import annotations

import numpy as np
from PIL import Image


def iso_noise(
    image: Image.Image,
    *,
    iso: float = 800.0,
    seed: int = 0,
    chroma: float = 0.25,
) -> Image.Image:
    """``iso`` scales noise; 100≈clean, 3200≈heavy (heuristic, not camera-calibrated)."""
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    rng = np.random.default_rng(seed)
    amount = max(0.0, (iso / 100.0 - 1.0)) * 0.01
    luma_n = rng.normal(0.0, amount, size=arr.shape[:2]).astype(np.float32)
    chroma_n = rng.normal(0.0, amount * chroma, size=arr.shape).astype(np.float32)
    out = arr + luma_n[..., None] + chroma_n
    return Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8), mode="RGB")

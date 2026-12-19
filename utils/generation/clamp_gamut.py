"""Simple gamut clamp / channel clip helpers for HDR-ish floats → display RGB."""

from __future__ import annotations

import numpy as np
from PIL import Image


def clamp_image(image: Image.Image) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


def soft_clip_array(arr: np.ndarray, *, knee: float = 0.9) -> np.ndarray:
    """Soft-clip float RGB in 0..1+ range toward 0..1."""
    x = np.asarray(arr, dtype=np.float32)
    out = x.copy()
    over = x > knee
    # asymptotic approach to 1
    out[over] = knee + (1.0 - knee) * (1.0 - np.exp(-(x[over] - knee) / max(1e-6, 1.0 - knee)))
    return np.clip(out, 0.0, 1.0)


def soft_clip_image(image: Image.Image, *, knee: float = 0.9) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return Image.fromarray((soft_clip_array(arr, knee=knee) * 255).astype(np.uint8), mode="RGB")

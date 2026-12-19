"""1D LUT apply for grade previews (identity / contrast / warm curves)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def make_contrast_lut(amount: float = 0.2) -> np.ndarray:
    x = np.linspace(0, 1, 256, dtype=np.float32)
    # S-curve
    y = 0.5 + (x - 0.5) * (1.0 + amount * 2.0)
    return np.clip(y * 255.0, 0, 255).astype(np.uint8)


def make_warm_lut(amount: float = 0.15) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.arange(256, dtype=np.float32)
    r = np.clip(x * (1.0 + amount), 0, 255).astype(np.uint8)
    g = x.astype(np.uint8)
    b = np.clip(x * (1.0 - amount * 0.8), 0, 255).astype(np.uint8)
    return r, g, b


def apply_lut_rgb(image: Image.Image, lut: np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray]) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
    if isinstance(lut, tuple):
        r, g, b = lut
        out = np.stack([r[arr[..., 0]], g[arr[..., 1]], b[arr[..., 2]]], axis=-1)
    else:
        out = lut[arr]
    return Image.fromarray(out, mode="RGB")

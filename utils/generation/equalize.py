"""Histogram equalization (per-channel or luma)."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps


def equalize_rgb(image: Image.Image) -> Image.Image:
    return ImageOps.equalize(image.convert("RGB"))


def equalize_luma(image: Image.Image) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    y = (0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]).astype(np.uint8)
    y_eq = np.asarray(ImageOps.equalize(Image.fromarray(y, mode="L")), dtype=np.float32)
    y0 = np.maximum(arr.mean(axis=2), 1.0)
    scale = (y_eq / y0)[..., None]
    out = np.clip(arr * scale, 0, 255)
    return Image.fromarray(out.astype(np.uint8), mode="RGB")

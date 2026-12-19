"""Blend toward overlay by a per-pixel absolute difference threshold."""

from __future__ import annotations

import numpy as np
from PIL import Image


def range_blend(base: Image.Image, overlay: Image.Image, *, threshold: float = 32.0) -> Image.Image:
    a = np.asarray(base.convert("RGB"), dtype=np.float32)
    b = np.asarray(overlay.convert("RGB").resize(base.size, Image.Resampling.BILINEAR), dtype=np.float32)
    diff = np.abs(a - b).mean(axis=-1, keepdims=True)
    mask = (diff <= threshold).astype(np.float32)
    out = a * (1.0 - mask) + b * mask
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")

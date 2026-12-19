"""Multiply-blend two RGB images."""

from __future__ import annotations

import numpy as np
from PIL import Image


def multiply_blend(base: Image.Image, overlay: Image.Image) -> Image.Image:
    a = np.asarray(base.convert("RGB"), dtype=np.float32)
    b = np.asarray(overlay.convert("RGB").resize(base.size, Image.Resampling.BILINEAR), dtype=np.float32)
    out = (a * b) / 255.0
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")

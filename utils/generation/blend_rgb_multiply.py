"""Multiply blend of two RGB images."""

from __future__ import annotations

import numpy as np
from PIL import Image


def blend_rgb_multiply(a: Image.Image, b: Image.Image) -> Image.Image:
    aa = np.asarray(a.convert("RGB"), dtype=np.float32) / 255.0
    bb = np.asarray(b.convert("RGB").resize(a.size), dtype=np.float32) / 255.0
    out = aa * bb
    return Image.fromarray(np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8), mode="RGB")

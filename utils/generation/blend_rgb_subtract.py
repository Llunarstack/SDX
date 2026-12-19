"""Subtract blend clamped to 0."""

from __future__ import annotations

import numpy as np
from PIL import Image


def blend_rgb_subtract(a: Image.Image, b: Image.Image) -> Image.Image:
    aa = np.asarray(a.convert("RGB"), dtype=np.int16)
    bb = np.asarray(b.convert("RGB").resize(a.size), dtype=np.int16)
    return Image.fromarray(np.clip(aa - bb, 0, 255).astype(np.uint8), mode="RGB")

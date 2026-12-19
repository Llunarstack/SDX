"""Darken two images (per-channel min)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def darken_stack_img(a: Image.Image, b: Image.Image) -> Image.Image:
    aa = np.asarray(a.convert("RGB"), dtype=np.uint8)
    bb = np.asarray(b.convert("RGB").resize(a.size, Image.Resampling.BILINEAR), dtype=np.uint8)
    return Image.fromarray(np.minimum(aa, bb), mode="RGB")

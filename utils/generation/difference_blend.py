"""Difference blend: abs(base - overlay)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def difference_blend(base: Image.Image, overlay: Image.Image) -> Image.Image:
    a = np.asarray(base.convert("RGB"), dtype=np.int16)
    b = np.asarray(overlay.convert("RGB").resize(base.size, Image.Resampling.BILINEAR), dtype=np.int16)
    return Image.fromarray(np.abs(a - b).astype(np.uint8), mode="RGB")

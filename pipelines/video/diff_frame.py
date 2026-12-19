"""Absolute difference of two frames."""

from __future__ import annotations

import numpy as np
from PIL import Image


def diff_frame(a: Image.Image, b: Image.Image) -> Image.Image:
    aa = np.asarray(a.convert("RGB"), dtype=np.int16)
    bb = np.asarray(b.convert("RGB").resize(a.size, Image.Resampling.BILINEAR), dtype=np.int16)
    out = np.abs(aa - bb).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")

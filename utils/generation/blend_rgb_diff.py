"""Absolute per-channel difference of two RGB images."""

from __future__ import annotations

import numpy as np
from PIL import Image


def blend_rgb_diff(a: Image.Image, b: Image.Image) -> Image.Image:
    aa = np.asarray(a.convert("RGB"), dtype=np.int16)
    bb = np.asarray(b.convert("RGB").resize(a.size), dtype=np.int16)
    return Image.fromarray(np.abs(aa - bb).astype(np.uint8), mode="RGB")

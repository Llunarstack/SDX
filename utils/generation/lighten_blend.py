"""Lighten blend: per-channel max of base and overlay."""

from __future__ import annotations

import numpy as np
from PIL import Image


def lighten_blend(base: Image.Image, overlay: Image.Image) -> Image.Image:
    a = np.asarray(base.convert("RGB"), dtype=np.uint8)
    b = np.asarray(overlay.convert("RGB").resize(base.size, Image.Resampling.BILINEAR), dtype=np.uint8)
    return Image.fromarray(np.maximum(a, b), mode="RGB")

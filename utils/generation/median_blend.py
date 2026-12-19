"""Per-pixel median of three RGB images (noise rejection)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def median_blend(a: Image.Image, b: Image.Image, c: Image.Image) -> Image.Image:
    size = a.size
    aa = np.asarray(a.convert("RGB"), dtype=np.uint8)
    bb = np.asarray(b.convert("RGB").resize(size, Image.Resampling.BILINEAR), dtype=np.uint8)
    cc = np.asarray(c.convert("RGB").resize(size, Image.Resampling.BILINEAR), dtype=np.uint8)
    stacked = np.stack([aa, bb, cc], axis=0)
    return Image.fromarray(np.median(stacked, axis=0).astype(np.uint8), mode="RGB")

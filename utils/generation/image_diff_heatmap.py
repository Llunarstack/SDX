"""Absolute RGB difference heatmap between two images."""

from __future__ import annotations

import numpy as np
from PIL import Image


def diff_heatmap(a: Image.Image, b: Image.Image, *, amplify: float = 1.0) -> Image.Image:
    if a.size != b.size:
        b = b.resize(a.size, Image.Resampling.BILINEAR)
    ra = np.asarray(a.convert("RGB"), dtype=np.float32)
    rb = np.asarray(b.convert("RGB"), dtype=np.float32)
    d = np.abs(ra - rb).mean(axis=-1) * float(amplify)
    d = np.clip(d, 0, 255).astype(np.uint8)
    # simple pyro LUT: black→red→yellow→white
    heat = np.zeros((d.shape[0], d.shape[1], 3), dtype=np.uint8)
    heat[..., 0] = d
    heat[..., 1] = np.clip(d.astype(np.int16) * 2 - 255, 0, 255).astype(np.uint8)
    heat[..., 2] = np.clip(d.astype(np.int16) * 3 - 510, 0, 255).astype(np.uint8)
    return Image.fromarray(heat, mode="RGB")

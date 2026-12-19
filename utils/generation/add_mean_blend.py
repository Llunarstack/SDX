"""Add the mean color of overlay to base (relative lift)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def add_mean_blend(base: Image.Image, overlay: Image.Image) -> Image.Image:
    a = np.asarray(base.convert("RGB"), dtype=np.float32)
    b = np.asarray(overlay.convert("RGB").resize(base.size, Image.Resampling.BILINEAR), dtype=np.float32)
    mean = b.reshape(-1, 3).mean(axis=0) - 128.0
    out = a + mean
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")

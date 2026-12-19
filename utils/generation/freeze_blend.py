"""Freeze blend mode."""

from __future__ import annotations

import numpy as np
from PIL import Image


def freeze_blend(base: Image.Image, overlay: Image.Image) -> Image.Image:
    a = np.asarray(base.convert("RGB"), dtype=np.float32)
    b = np.asarray(overlay.convert("RGB").resize(base.size, Image.Resampling.BILINEAR), dtype=np.float32)
    out = np.where(b >= 255.0 - 1e-3, 255.0, np.minimum(255.0, ((255.0 - a) ** 2) / np.maximum(255.0 - b, 1e-3)))
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")

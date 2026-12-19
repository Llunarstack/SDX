"""Softer color burn variant."""

from __future__ import annotations

import numpy as np
from PIL import Image


def soft_burn(base: Image.Image, overlay: Image.Image) -> Image.Image:
    a = np.asarray(base.convert("RGB"), dtype=np.float32) / 255.0
    b = np.asarray(overlay.convert("RGB").resize(base.size, Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    out = 1.0 - np.clip((1.0 - a) / np.maximum(0.5 + 0.5 * b, 1e-6), 0, 1)
    return Image.fromarray((np.clip(out, 0, 1) * 255.0).astype(np.uint8), mode="RGB")

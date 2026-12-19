"""Vivid light blend (color burn/dodge hybrid)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def vivid_light(base: Image.Image, overlay: Image.Image) -> Image.Image:
    a = np.asarray(base.convert("RGB"), dtype=np.float32) / 255.0
    b = np.asarray(overlay.convert("RGB").resize(base.size, Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    burn = 1.0 - np.clip((1.0 - a) / np.maximum(2.0 * b, 1e-6), 0, 1)
    dodge = np.clip(a / np.maximum(2.0 * (1.0 - b), 1e-6), 0, 1)
    out = np.where(b <= 0.5, burn, dodge)
    return Image.fromarray((np.clip(out, 0, 1) * 255.0).astype(np.uint8), mode="RGB")

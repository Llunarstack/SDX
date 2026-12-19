"""Soft-light blend (pegtop formula)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def soft_light(base: Image.Image, overlay: Image.Image) -> Image.Image:
    a = np.asarray(base.convert("RGB"), dtype=np.float32) / 255.0
    b = np.asarray(overlay.convert("RGB").resize(base.size, Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    out = (1 - 2 * b) * a * a + 2 * b * a
    return Image.fromarray(np.clip(out * 255.0, 0, 255).astype(np.uint8), mode="RGB")

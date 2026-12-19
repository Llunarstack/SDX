"""Soft-light blend (Pegtop formula)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def blend_rgb_soft_light(a: Image.Image, b: Image.Image) -> Image.Image:
    base = np.asarray(a.convert("RGB"), dtype=np.float32) / 255.0
    blend = np.asarray(b.convert("RGB").resize(a.size), dtype=np.float32) / 255.0
    out = (1.0 - 2.0 * blend) * base * base + 2.0 * blend * base
    return Image.fromarray(np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8), mode="RGB")

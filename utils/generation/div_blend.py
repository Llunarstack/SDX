"""Divide blend: base / overlay (scaled)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def divide_blend(base: Image.Image, overlay: Image.Image) -> Image.Image:
    a = np.asarray(base.convert("RGB"), dtype=np.float32)
    b = np.asarray(overlay.convert("RGB").resize(base.size, Image.Resampling.BILINEAR), dtype=np.float32)
    out = np.divide(a * 255.0, np.maximum(b, 1.0), out=np.zeros_like(a), where=b > 1.0)
    # when b<=1 treat as max
    out = np.where(b <= 1.0, 255.0, out)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")

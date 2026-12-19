"""Phoenix blend: min(base,overlay) - max(base,overlay) + 1 (normalized)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def phoenix_blend(base: Image.Image, overlay: Image.Image) -> Image.Image:
    a = np.asarray(base.convert("RGB"), dtype=np.float32) / 255.0
    b = np.asarray(overlay.convert("RGB").resize(base.size, Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    out = np.minimum(a, b) - np.maximum(a, b) + 1.0
    return Image.fromarray(np.clip(out * 255.0, 0, 255).astype(np.uint8), mode="RGB")

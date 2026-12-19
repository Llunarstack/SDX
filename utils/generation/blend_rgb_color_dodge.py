"""Color dodge blend."""

from __future__ import annotations

import numpy as np
from PIL import Image


def blend_rgb_color_dodge(a: Image.Image, b: Image.Image) -> Image.Image:
    base = np.asarray(a.convert("RGB"), dtype=np.float32) / 255.0
    blend = np.asarray(b.convert("RGB").resize(a.size), dtype=np.float32) / 255.0
    out = np.where(blend >= 1.0 - 1e-8, 1.0, np.clip(base / (1.0 - blend + 1e-8), 0.0, 1.0))
    return Image.fromarray(np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8), mode="RGB")

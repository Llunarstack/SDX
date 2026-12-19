"""Mean blend of two RGB images (same size)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def blend_rgb_mean(a: Image.Image, b: Image.Image) -> Image.Image:
    aa = np.asarray(a.convert("RGB"), dtype=np.float32)
    bb = np.asarray(b.convert("RGB").resize(a.size), dtype=np.float32)
    out = 0.5 * (aa + bb)
    return Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8), mode="RGB")

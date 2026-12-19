"""Apply global opacity by multiplying alpha (or creating RGBA)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def opacity(image: Image.Image, alpha: float) -> Image.Image:
    a = float(min(1.0, max(0.0, alpha)))
    rgba = np.asarray(image.convert("RGBA"), dtype=np.float32)
    rgba[..., 3] *= a
    return Image.fromarray(np.clip(rgba, 0, 255).astype(np.uint8), mode="RGBA")

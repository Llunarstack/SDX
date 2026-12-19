"""Linear burn: base + overlay - 1 (clamped)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def linear_burn(base: Image.Image, overlay: Image.Image) -> Image.Image:
    a = np.asarray(base.convert("RGB"), dtype=np.float32) / 255.0
    b = np.asarray(overlay.convert("RGB").resize(base.size, Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    out = np.clip(a + b - 1.0, 0, 1)
    return Image.fromarray((out * 255.0).astype(np.uint8), mode="RGB")

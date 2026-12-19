"""Pin light blend."""

from __future__ import annotations

import numpy as np
from PIL import Image


def pin_light(base: Image.Image, overlay: Image.Image) -> Image.Image:
    a = np.asarray(base.convert("RGB"), dtype=np.float32)
    b = np.asarray(overlay.convert("RGB").resize(base.size, Image.Resampling.BILINEAR), dtype=np.float32)
    out = np.where(b < 128, np.minimum(a, 2 * b), np.maximum(a, 2 * b - 255))
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")

"""Pin light blend."""

from __future__ import annotations

import numpy as np
from PIL import Image


def blend_rgb_pin_light(a: Image.Image, b: Image.Image) -> Image.Image:
    base = np.asarray(a.convert("RGB"), dtype=np.float32) / 255.0
    blend = np.asarray(b.convert("RGB").resize(a.size), dtype=np.float32) / 255.0
    out = np.where(blend < 0.5, np.minimum(base, 2.0 * blend), np.maximum(base, 2.0 * blend - 1.0))
    return Image.fromarray(np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8), mode="RGB")

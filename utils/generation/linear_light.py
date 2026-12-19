"""Linear light blend: ``base + 2*overlay - 1`` (clamped)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def linear_light(base: Image.Image, overlay: Image.Image) -> Image.Image:
    a = np.asarray(base.convert("RGB"), dtype=np.float32) / 255.0
    b = np.asarray(overlay.convert("RGB").resize(base.size, Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    out = a + 2.0 * b - 1.0
    return Image.fromarray((np.clip(out, 0, 1) * 255.0).astype(np.uint8), mode="RGB")

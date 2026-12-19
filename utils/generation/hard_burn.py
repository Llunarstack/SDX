"""Hard color burn (stronger shadows)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def hard_burn(base: Image.Image, overlay: Image.Image) -> Image.Image:
    a = np.asarray(base.convert("RGB"), dtype=np.float32) / 255.0
    b = np.asarray(overlay.convert("RGB").resize(base.size, Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    out = np.where(b <= 1e-6, 0.0, 1.0 - np.clip((1.0 - a) / np.maximum(b, 1e-6), 0, 1))
    out = np.clip(out * 0.9, 0, 1)
    return Image.fromarray((out * 255.0).astype(np.uint8), mode="RGB")

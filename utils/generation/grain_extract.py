"""Grain extract blend: base - overlay + 128 (clamped)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def grain_extract(base: Image.Image, overlay: Image.Image) -> Image.Image:
    a = np.asarray(base.convert("RGB"), dtype=np.float32)
    b = np.asarray(overlay.convert("RGB").resize(base.size, Image.Resampling.BILINEAR), dtype=np.float32)
    out = a - b + 128.0
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")

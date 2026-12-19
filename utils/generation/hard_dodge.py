"""Hard color dodge (stronger highlights)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def hard_dodge(base: Image.Image, overlay: Image.Image) -> Image.Image:
    a = np.asarray(base.convert("RGB"), dtype=np.float32) / 255.0
    b = np.asarray(overlay.convert("RGB").resize(base.size, Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    out = np.where(b >= 1.0 - 1e-6, 1.0, np.clip(a / np.maximum(1.0 - b, 1e-6), 0, 1))
    # boost
    out = np.clip(out * 1.15, 0, 1)
    return Image.fromarray((out * 255.0).astype(np.uint8), mode="RGB")

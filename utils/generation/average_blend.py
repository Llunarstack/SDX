"""Average (mean) blend of two RGB images."""

from __future__ import annotations

import numpy as np
from PIL import Image


def average_blend(base: Image.Image, overlay: Image.Image) -> Image.Image:
    a = np.asarray(base.convert("RGB"), dtype=np.float32)
    b = np.asarray(overlay.convert("RGB").resize(base.size, Image.Resampling.BILINEAR), dtype=np.float32)
    return Image.fromarray(((a + b) * 0.5).astype(np.uint8), mode="RGB")

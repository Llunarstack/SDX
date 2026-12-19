"""Per-channel min blend of two RGB images."""

from __future__ import annotations

import numpy as np
from PIL import Image


def blend_rgb_min(a: Image.Image, b: Image.Image) -> Image.Image:
    aa = np.asarray(a.convert("RGB"), dtype=np.uint8)
    bb = np.asarray(b.convert("RGB").resize(a.size), dtype=np.uint8)
    return Image.fromarray(np.minimum(aa, bb), mode="RGB")

"""Build L image from [0,1] float array."""

from __future__ import annotations

import numpy as np
from PIL import Image


def unit_to_luma_image(arr: np.ndarray) -> Image.Image:
    a = np.asarray(arr, dtype=np.float32)
    clipped = np.clip(a, 0.0, 1.0)
    u8 = (clipped * 255.0 + 0.5).astype(np.uint8)
    return Image.fromarray(u8, mode="L")

"""Weighted RGB→gray with custom channel weights."""

from __future__ import annotations

import numpy as np
from PIL import Image


def rgb_to_gray_weights(
    image: Image.Image,
    wr: float = 0.299,
    wg: float = 0.587,
    wb: float = 0.114,
) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    gray = wr * arr[..., 0] + wg * arr[..., 1] + wb * arr[..., 2]
    u8 = np.clip(gray + 0.5, 0, 255).astype(np.uint8)
    return Image.fromarray(u8, mode="L")

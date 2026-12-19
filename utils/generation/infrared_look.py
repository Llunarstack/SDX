"""Fake infrared: swap/boost green→red channel look."""

from __future__ import annotations

import numpy as np
from PIL import Image


def infrared_look(image: Image.Image) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    # Classic false-IR: foliage (green) becomes bright; sky darkens
    out_r = np.clip(g * 1.2, 0, 255)
    out_g = np.clip(b * 0.6 + r * 0.2, 0, 255)
    out_b = np.clip(b * 0.4, 0, 255)
    out = np.stack([out_r, out_g, out_b], axis=-1)
    return Image.fromarray(out.astype(np.uint8), mode="RGB")

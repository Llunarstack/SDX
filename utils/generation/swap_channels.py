"""Swap two RGB channels."""

from __future__ import annotations

import numpy as np
from PIL import Image


def swap_channels(image: Image.Image, a: int, b: int) -> Image.Image:
    i, j = int(a), int(b)
    if i not in (0, 1, 2) or j not in (0, 1, 2):
        raise ValueError("channels must be 0, 1, or 2")
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    rgb[..., i], rgb[..., j] = rgb[..., j].copy(), rgb[..., i].copy()
    return Image.fromarray(rgb, mode="RGB")

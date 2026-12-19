"""Swap image colors toward a target palette via nearest RGB match."""

from __future__ import annotations

import numpy as np
from PIL import Image


def palette_swap(
    img: Image.Image,
    palette: list[tuple[int, int, int]],
) -> Image.Image:
    if not palette:
        return img.convert("RGB")
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    pal = np.asarray(palette, dtype=np.float32)
    flat = arr.reshape(-1, 3)
    # distances (N, K)
    d = ((flat[:, None, :] - pal[None, :, :]) ** 2).sum(axis=-1)
    idx = d.argmin(axis=1)
    out = pal[idx].reshape(arr.shape).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")

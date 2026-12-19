"""Horizontal slice glitch shift."""

from __future__ import annotations

import numpy as np
from PIL import Image


def glitch_slice(
    image: Image.Image,
    *,
    band_h: int = 4,
    max_shift: int = 8,
    seed: int = 0,
) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    h, w = arr.shape[:2]
    bh = max(1, int(band_h))
    rng = np.random.default_rng(int(seed))
    for y in range(0, h, bh):
        shift = int(rng.integers(-max_shift, max_shift + 1))
        arr[y : y + bh] = np.roll(arr[y : y + bh], shift, axis=1)
    return Image.fromarray(arr, mode="RGB")

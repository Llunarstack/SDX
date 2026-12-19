"""Extract R/G/B channel as L image (0/1/2)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def extract_channel(image: Image.Image, channel: int = 0) -> Image.Image:
    c = int(channel)
    if c not in (0, 1, 2):
        raise ValueError("channel must be 0, 1, or 2")
    arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
    return Image.fromarray(arr[..., c], mode="L")

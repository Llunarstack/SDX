"""Replace one RGB channel with an L image."""

from __future__ import annotations

import numpy as np
from PIL import Image


def set_channel(image: Image.Image, channel: int, source: Image.Image) -> Image.Image:
    c = int(channel)
    if c not in (0, 1, 2):
        raise ValueError("channel must be 0, 1, or 2")
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    ch = np.asarray(source.convert("L").resize((rgb.shape[1], rgb.shape[0])), dtype=np.uint8)
    rgb[..., c] = ch
    return Image.fromarray(rgb, mode="RGB")

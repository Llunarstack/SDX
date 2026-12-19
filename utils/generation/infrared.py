"""False-color infrared look (swap/stretch channels)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def infrared_look(image: Image.Image) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    # Classic false-color IR: vegetation bright red proxy via green→red
    out = np.stack([g, b, r * 0.6 + b * 0.4], axis=-1)
    return Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8), mode="RGB")

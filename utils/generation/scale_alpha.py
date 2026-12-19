"""Scale the alpha channel of an RGBA image."""

from __future__ import annotations

import numpy as np
from PIL import Image


def scale_alpha(img: Image.Image, *, factor: float = 0.5) -> Image.Image:
    rgba = img.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.float32)
    arr[..., 3] = np.clip(arr[..., 3] * float(factor), 0, 255)
    return Image.fromarray(arr.astype(np.uint8), mode="RGBA")

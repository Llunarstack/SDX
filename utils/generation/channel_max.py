"""Max across RGB channels → L image."""

from __future__ import annotations

import numpy as np
from PIL import Image


def channel_max(image: Image.Image) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
    return Image.fromarray(arr.max(axis=2), mode="L")

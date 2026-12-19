"""|R-B| as L image."""

from __future__ import annotations

import numpy as np
from PIL import Image


def channel_diff_rb(image: Image.Image) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.int16)
    diff = np.abs(arr[..., 0] - arr[..., 2]).astype(np.uint8)
    return Image.fromarray(diff, mode="L")

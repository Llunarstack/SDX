"""|G-B| as L image."""

from __future__ import annotations

import numpy as np
from PIL import Image


def channel_diff_gb(image: Image.Image) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.int16)
    diff = np.abs(arr[..., 1] - arr[..., 2]).astype(np.uint8)
    return Image.fromarray(diff, mode="L")

"""Mean RGB of an image (for palette / DNA helpers)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def mean_color(image: Image.Image) -> tuple[int, int, int]:
    arr = np.asarray(image.convert("RGB"), dtype=np.float64)
    m = arr.reshape(-1, 3).mean(axis=0)
    return int(round(m[0])), int(round(m[1])), int(round(m[2]))

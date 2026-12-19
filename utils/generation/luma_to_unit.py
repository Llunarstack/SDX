"""Luma as float32 array in [0,1]."""

from __future__ import annotations

import numpy as np
from PIL import Image


def luma_to_unit(image: Image.Image) -> np.ndarray:
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    return gray / 255.0

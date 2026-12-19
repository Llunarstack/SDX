"""Stddev of luminance."""

from __future__ import annotations

import numpy as np
from PIL import Image


def std_luma(image: Image.Image) -> float:
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    return float(np.std(gray))

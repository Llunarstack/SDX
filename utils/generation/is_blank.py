"""Detect near-blank (flat) images for immune / QC."""

from __future__ import annotations

import numpy as np
from PIL import Image


def is_blank(image: Image.Image, *, std_thresh: float = 1.0) -> bool:
    arr = np.asarray(image.convert("L"), dtype=np.float32)
    return float(arr.std()) < std_thresh

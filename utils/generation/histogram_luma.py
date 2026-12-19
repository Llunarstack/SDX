"""256-bin luminance histogram."""

from __future__ import annotations

import numpy as np
from PIL import Image


def histogram_luma(image: Image.Image) -> np.ndarray:
    gray = np.asarray(image.convert("L"), dtype=np.uint8).reshape(-1)
    hist = np.bincount(gray, minlength=256).astype(np.int64)
    return hist

"""Sample skewness of luma pixels."""

from __future__ import annotations

import numpy as np
from PIL import Image

from utils.audio.skew_signal import skew_signal


def luma_skew(image: Image.Image) -> float:
    gray = np.asarray(image.convert("L"), dtype=np.float64).reshape(-1)
    return skew_signal(gray)

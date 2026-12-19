"""IQR of luma pixels."""

from __future__ import annotations

import numpy as np
from PIL import Image

from utils.audio.iqr_signal import iqr_signal


def luma_iqr(image: Image.Image) -> float:
    gray = np.asarray(image.convert("L"), dtype=np.float32).reshape(-1)
    return iqr_signal(gray)

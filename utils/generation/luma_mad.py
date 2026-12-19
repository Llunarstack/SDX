"""MAD of luma pixels."""

from __future__ import annotations

import numpy as np
from PIL import Image

from utils.audio.mad_signal import mad_signal


def luma_mad(image: Image.Image) -> float:
    gray = np.asarray(image.convert("L"), dtype=np.float32).reshape(-1)
    return mad_signal(gray)

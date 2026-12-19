"""Excess kurtosis of luma pixels."""

from __future__ import annotations

import numpy as np
from PIL import Image

from utils.audio.kurtosis_signal import kurtosis_signal


def luma_kurtosis(image: Image.Image) -> float:
    gray = np.asarray(image.convert("L"), dtype=np.float64).reshape(-1)
    return kurtosis_signal(gray)

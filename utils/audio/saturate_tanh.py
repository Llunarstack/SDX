"""tanh saturation drive."""

from __future__ import annotations

import numpy as np

from utils.audio.soft_clip import soft_clip


def saturate_tanh(x: np.ndarray, drive: float = 2.0) -> np.ndarray:
    return soft_clip(x, drive=drive)

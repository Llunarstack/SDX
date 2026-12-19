"""(min, max) of mono samples."""

from __future__ import annotations

import numpy as np

from utils.audio.max_signal import max_signal
from utils.audio.min_signal import min_signal


def range_signal(x: np.ndarray) -> tuple[float, float]:
    return min_signal(x), max_signal(x)

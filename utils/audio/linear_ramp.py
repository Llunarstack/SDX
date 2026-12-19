"""Linear ramp mono from start to end over n samples."""

from __future__ import annotations

import numpy as np


def linear_ramp(n: int, start: float = 0.0, end: float = 1.0) -> np.ndarray:
    length = max(0, int(n))
    if length == 0:
        return np.zeros(0, dtype=np.float32)
    if length == 1:
        return np.array([float(start)], dtype=np.float32)
    return np.linspace(float(start), float(end), length, dtype=np.float32)

"""RMS amplitude."""

from __future__ import annotations

import numpy as np


def rms(x: np.ndarray) -> float:
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    if a.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(a * a)))

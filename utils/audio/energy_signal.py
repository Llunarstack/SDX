"""Sum of squares energy of a mono signal."""

from __future__ import annotations

import numpy as np


def energy_signal(x: np.ndarray) -> float:
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    if a.size == 0:
        return 0.0
    return float(np.sum(a * a))

"""Maximum absolute sample value."""

from __future__ import annotations

import numpy as np


def max_abs(x: np.ndarray) -> float:
    a = np.asarray(x, dtype=np.float32)
    if a.size == 0:
        return 0.0
    return float(np.max(np.abs(a)))

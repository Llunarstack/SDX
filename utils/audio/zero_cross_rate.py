"""Zero-crossing rate of a mono signal."""

from __future__ import annotations

import numpy as np


def zero_cross_rate(x: np.ndarray) -> float:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    if a.size < 2:
        return 0.0
    signs = np.sign(a)
    signs[signs == 0] = 1
    crosses = np.sum(signs[1:] * signs[:-1] < 0)
    return float(crosses) / float(a.size - 1)

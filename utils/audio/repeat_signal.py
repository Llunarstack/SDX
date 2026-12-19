"""Repeat a mono buffer N times."""

from __future__ import annotations

import numpy as np


def repeat_signal(x: np.ndarray, times: int) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    n = max(0, int(times))
    if n == 0 or a.size == 0:
        return np.zeros(0, dtype=np.float32)
    return np.tile(a, n)

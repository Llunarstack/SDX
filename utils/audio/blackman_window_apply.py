"""Apply a Blackman window to a mono buffer."""

from __future__ import annotations

import numpy as np


def blackman_window_apply(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    if a.size == 0:
        return a.copy()
    n = a.size
    i = np.arange(n, dtype=np.float32)
    denom = max(1, n - 1)
    w = 0.42 - 0.5 * np.cos(2 * np.pi * i / denom) + 0.08 * np.cos(4 * np.pi * i / denom)
    return (a * w).astype(np.float32)

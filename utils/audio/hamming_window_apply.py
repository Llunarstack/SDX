"""Apply a Hamming window to a mono buffer."""

from __future__ import annotations

import numpy as np


def hamming_window_apply(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    if a.size == 0:
        return a.copy()
    n = a.size
    w = 0.54 - 0.46 * np.cos(2.0 * np.pi * np.arange(n, dtype=np.float32) / max(1, n - 1))
    return (a * w).astype(np.float32)

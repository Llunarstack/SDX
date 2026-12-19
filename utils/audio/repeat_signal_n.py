"""Concatenate mono signal n times."""

from __future__ import annotations

import numpy as np


def repeat_signal_n(x: np.ndarray, n: int) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    k = max(0, int(n))
    if k == 0 or a.size == 0:
        return np.zeros(0, dtype=np.float32)
    return np.tile(a, k).astype(np.float32)

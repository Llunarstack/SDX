"""First-order pre-emphasis filter y[n] = x[n] - coef * x[n-1]."""

from __future__ import annotations

import numpy as np


def preemphasis(x: np.ndarray, *, coef: float = 0.97) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    if a.size == 0:
        return a.copy()
    out = np.empty_like(a)
    out[0] = a[0]
    c = float(coef)
    out[1:] = a[1:] - c * a[:-1]
    return out

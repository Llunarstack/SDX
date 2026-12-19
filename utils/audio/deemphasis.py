"""Inverse of simple pre-emphasis (one-pole IIR)."""

from __future__ import annotations

import numpy as np


def deemphasis(x: np.ndarray, *, coef: float = 0.97) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    if a.size == 0:
        return a.copy()
    out = np.empty_like(a)
    c = float(coef)
    out[0] = a[0]
    for i in range(1, a.size):
        out[i] = float(a[i]) + c * float(out[i - 1])
    return out.astype(np.float32)

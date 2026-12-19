"""Upsample mono by integer factor with linear interpolation."""

from __future__ import annotations

import numpy as np


def upsample_linear(x: np.ndarray, factor: int) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    f = max(1, int(factor))
    if a.size == 0 or f == 1:
        return a.copy()
    n = (a.size - 1) * f + 1
    out = np.empty(n, dtype=np.float32)
    for i in range(a.size - 1):
        for k in range(f):
            t = k / float(f)
            out[i * f + k] = (1.0 - t) * a[i] + t * a[i + 1]
    out[-1] = a[-1]
    return out

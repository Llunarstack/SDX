"""Downsample mono by integer factor with sample-and-hold."""

from __future__ import annotations

import numpy as np


def downsample_hold(x: np.ndarray, factor: int) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    f = max(1, int(factor))
    if a.size == 0:
        return a.copy()
    kept = a[::f]
    return np.repeat(kept, f)[: a.size].astype(np.float32)

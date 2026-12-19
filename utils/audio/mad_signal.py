"""Median absolute deviation."""

from __future__ import annotations

import numpy as np


def mad_signal(x: np.ndarray) -> float:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    if a.size == 0:
        return 0.0
    med = float(np.median(a))
    return float(np.median(np.abs(a - med)))

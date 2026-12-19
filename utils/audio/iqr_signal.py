"""Interquartile range of mono samples."""

from __future__ import annotations

import numpy as np


def iqr_signal(x: np.ndarray) -> float:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    if a.size == 0:
        return 0.0
    q75, q25 = np.percentile(a, [75, 25])
    return float(q75 - q25)

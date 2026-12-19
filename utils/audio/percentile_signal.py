"""Percentile of mono samples."""

from __future__ import annotations

import numpy as np


def percentile_signal(x: np.ndarray, q: float) -> float:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    if a.size == 0:
        return 0.0
    return float(np.percentile(a, float(q)))

"""Minimum absolute sample among non-empty buffer (else 0)."""

from __future__ import annotations

import numpy as np


def min_abs(x: np.ndarray) -> float:
    a = np.asarray(x, dtype=np.float32)
    if a.size == 0:
        return 0.0
    return float(np.min(np.abs(a)))

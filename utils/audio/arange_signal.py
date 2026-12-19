"""Linspace-like ramp from 0..1 over n samples (exclusive end)."""

from __future__ import annotations

import numpy as np


def arange_signal(n: int) -> np.ndarray:
    m = max(0, int(n))
    if m == 0:
        return np.zeros(0, dtype=np.float32)
    return np.linspace(0.0, 1.0, m, endpoint=False, dtype=np.float32)

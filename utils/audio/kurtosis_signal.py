"""Excess kurtosis (Fisher, bias-corrected)."""

from __future__ import annotations

import numpy as np


def kurtosis_signal(x: np.ndarray) -> float:
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    n = int(a.size)
    if n < 4:
        return 0.0
    m = float(np.mean(a))
    s = float(np.std(a, ddof=1))
    if s <= 0.0:
        return 0.0
    m4 = float(np.mean((a - m) ** 4))
    g2 = m4 / (s**4) - 3.0
    return float(
        ((n - 1) / ((n - 2) * (n - 3))) * ((n + 1) * g2 + 6.0)
    )

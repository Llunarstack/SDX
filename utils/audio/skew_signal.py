"""Sample skewness (bias-corrected Fisher)."""

from __future__ import annotations

import numpy as np


def skew_signal(x: np.ndarray) -> float:
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    n = int(a.size)
    if n < 3:
        return 0.0
    m = float(np.mean(a))
    s = float(np.std(a, ddof=1))
    if s <= 0.0:
        return 0.0
    m3 = float(np.mean((a - m) ** 3))
    g1 = m3 / (s**3)
    return float(np.sqrt(n * (n - 1)) / (n - 2) * g1)

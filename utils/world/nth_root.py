"""Real nth root for non-negative values."""

from __future__ import annotations

import math


def nth_root(value: float, n: float) -> float:
    v = float(value)
    k = float(n)
    if k == 0:
        raise ValueError("n must be non-zero")
    if v < 0:
        raise ValueError("value must be non-negative")
    return math.pow(v, 1.0 / k)

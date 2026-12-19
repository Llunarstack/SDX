"""Exponential linear unit."""

from __future__ import annotations

import math


def elu(x: float, alpha: float = 1.0) -> float:
    v = float(x)
    if v >= 0.0:
        return v
    return float(alpha) * (math.exp(v) - 1.0)

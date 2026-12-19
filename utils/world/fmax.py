"""NaN-aware max of two floats."""

from __future__ import annotations

import math


def fmax(a: float, b: float) -> float:
    a, b = float(a), float(b)
    if math.isnan(a):
        return b
    if math.isnan(b):
        return a
    return a if a >= b else b

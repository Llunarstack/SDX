"""Base-2 exponential (2**x)."""

from __future__ import annotations

import math


def exp2(value: float) -> float:
    return math.pow(2.0, float(value))

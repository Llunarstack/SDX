"""Cube root."""

from __future__ import annotations

import math


def cbrt(value: float) -> float:
    return math.copysign(abs(float(value)) ** (1.0 / 3.0), float(value))

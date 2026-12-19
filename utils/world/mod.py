"""Euclidean modulo that keeps the sign of the divisor (GLSL-like)."""

from __future__ import annotations

import math


def mod(x: float, y: float) -> float:
    if y == 0:
        raise ZeroDivisionError("mod by zero")
    return float(x - y * math.floor(x / y))

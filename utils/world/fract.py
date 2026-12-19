"""Fractional part of a float (toward zero)."""

from __future__ import annotations

import math


def fract(value: float) -> float:
    return float(value - math.trunc(value))

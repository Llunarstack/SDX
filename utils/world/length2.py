"""Euclidean length of 2D vector."""

from __future__ import annotations

import math


def length2(x: float, y: float) -> float:
    return math.hypot(float(x), float(y))

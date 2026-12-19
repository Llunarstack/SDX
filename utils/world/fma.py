"""Fused multiply-add: a*b + c."""

from __future__ import annotations

import math


def fma(a: float, b: float, c: float) -> float:
    if hasattr(math, "fma"):
        return float(math.fma(float(a), float(b), float(c)))
    return float(a) * float(b) + float(c)

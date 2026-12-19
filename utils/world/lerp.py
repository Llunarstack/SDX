"""Linear interpolate between a and b by t."""

from __future__ import annotations


def lerp(a: float, b: float, t: float) -> float:
    return float(a) + (float(b) - float(a)) * float(t)

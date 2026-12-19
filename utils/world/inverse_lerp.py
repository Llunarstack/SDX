"""Inverse linear interpolation: map value to [0,1] given endpoints."""

from __future__ import annotations


def inverse_lerp(a: float, b: float, value: float) -> float:
    if a == b:
        return 0.0
    return float((value - a) / (b - a))

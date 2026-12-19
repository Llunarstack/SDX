"""Inverse lerp: map value from [a,b] into unit interval."""

from __future__ import annotations


def inv_lerp(a: float, b: float, value: float) -> float:
    den = float(b) - float(a)
    if den == 0.0:
        return 0.0
    return (float(value) - float(a)) / den

"""Safe multiplicative inverse."""

from __future__ import annotations


def inverse(value: float, *, default: float = 0.0) -> float:
    v = float(value)
    if v == 0.0:
        return float(default)
    return 1.0 / v

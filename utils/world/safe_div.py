"""Division with zero-denominator guard."""

from __future__ import annotations


def safe_div(num: float, den: float, *, default: float = 0.0) -> float:
    d = float(den)
    if d == 0.0:
        return float(default)
    return float(num) / d

"""Min-max normalize a float into [0,1]."""

from __future__ import annotations


def min_max_norm(value: float, lo: float, hi: float) -> float:
    span = float(hi) - float(lo)
    if span == 0.0:
        return 0.0
    return (float(value) - float(lo)) / span

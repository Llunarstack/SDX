"""Huber loss for scalar residual."""

from __future__ import annotations


def huber(residual: float, delta: float = 1.0) -> float:
    r = abs(float(residual))
    d = abs(float(delta))
    if r <= d:
        return 0.5 * r * r
    return d * (r - 0.5 * d)

"""Normalize 2D vector to unit length (or zero)."""

from __future__ import annotations

from utils.world.length2 import length2


def normalize2(x: float, y: float, eps: float = 1e-12) -> tuple[float, float]:
    n = length2(x, y)
    if n <= float(eps):
        return 0.0, 0.0
    return float(x) / n, float(y) / n

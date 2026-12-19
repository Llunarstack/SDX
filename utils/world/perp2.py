"""Perpendicular of 2D vector: (-y, x)."""

from __future__ import annotations


def perp2(x: float, y: float) -> tuple[float, float]:
    return -float(y), float(x)

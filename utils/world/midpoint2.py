"""Midpoint between two 2D points."""

from __future__ import annotations

from utils.world.lerp2 import lerp2


def midpoint2(ax: float, ay: float, bx: float, by: float) -> tuple[float, float]:
    return lerp2(ax, ay, bx, by, 0.5)

"""Euclidean distance between 2D points."""

from __future__ import annotations

from utils.world.length2 import length2


def dist2(ax: float, ay: float, bx: float, by: float) -> float:
    return length2(float(bx) - float(ax), float(by) - float(ay))

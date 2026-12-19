"""2D cross product magnitude ax*by - ay*bx."""

from __future__ import annotations


def cross2(ax: float, ay: float, bx: float, by: float) -> float:
    return float(ax) * float(by) - float(ay) * float(bx)

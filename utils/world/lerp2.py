"""Linear interpolate 2D points."""

from __future__ import annotations


def lerp2(ax: float, ay: float, bx: float, by: float, t: float) -> tuple[float, float]:
    tt = float(t)
    return float(ax) + (float(bx) - float(ax)) * tt, float(ay) + (float(by) - float(ay)) * tt

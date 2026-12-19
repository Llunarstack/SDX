"""Width of AABB."""

from __future__ import annotations


def width_bbox2(minx: float, miny: float, maxx: float, maxy: float) -> float:
    _ = miny, maxy
    return max(0.0, float(maxx) - float(minx))

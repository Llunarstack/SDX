"""Height of AABB."""

from __future__ import annotations


def height_bbox2(minx: float, miny: float, maxx: float, maxy: float) -> float:
    _ = minx, maxx
    return max(0.0, float(maxy) - float(miny))

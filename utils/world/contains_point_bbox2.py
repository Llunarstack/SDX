"""True if point is inside AABB (inclusive)."""

from __future__ import annotations


def contains_point_bbox2(
    minx: float, miny: float, maxx: float, maxy: float, x: float, y: float
) -> bool:
    return float(minx) <= float(x) <= float(maxx) and float(miny) <= float(y) <= float(maxy)

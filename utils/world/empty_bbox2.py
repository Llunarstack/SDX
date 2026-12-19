"""True if AABB has zero or negative area."""

from __future__ import annotations

from utils.world.area_bbox2 import area_bbox2


def empty_bbox2(minx: float, miny: float, maxx: float, maxy: float) -> bool:
    return area_bbox2(minx, miny, maxx, maxy) <= 0.0

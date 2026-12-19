"""Perimeter of AABB."""

from __future__ import annotations

from utils.world.height_bbox2 import height_bbox2
from utils.world.width_bbox2 import width_bbox2


def perimeter_bbox2(minx: float, miny: float, maxx: float, maxy: float) -> float:
    return 2.0 * (
        width_bbox2(minx, miny, maxx, maxy) + height_bbox2(minx, miny, maxx, maxy)
    )

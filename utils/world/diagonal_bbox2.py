"""Diagonal length of AABB."""

from __future__ import annotations

import math

from utils.world.height_bbox2 import height_bbox2
from utils.world.width_bbox2 import width_bbox2


def diagonal_bbox2(minx: float, miny: float, maxx: float, maxy: float) -> float:
    return math.hypot(
        width_bbox2(minx, miny, maxx, maxy),
        height_bbox2(minx, miny, maxx, maxy),
    )

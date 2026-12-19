"""Set-union area of two AABBs."""

from __future__ import annotations

from utils.world.area_bbox2 import area_bbox2
from utils.world.area_intersection_bbox2 import area_intersection_bbox2


def area_union_bbox2(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    return area_bbox2(*a) + area_bbox2(*b) - area_intersection_bbox2(a, b)

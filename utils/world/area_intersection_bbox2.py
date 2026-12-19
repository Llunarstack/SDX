"""Intersection area of two AABBs."""

from __future__ import annotations

from utils.world.area_bbox2 import area_bbox2
from utils.world.intersect_bbox2 import intersect_bbox2


def area_intersection_bbox2(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    inter = intersect_bbox2(a, b)
    return 0.0 if inter is None else area_bbox2(*inter)

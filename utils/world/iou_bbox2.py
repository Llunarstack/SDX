"""IoU of two AABBs."""

from __future__ import annotations

from utils.world.area_bbox2 import area_bbox2
from utils.world.intersect_bbox2 import intersect_bbox2


def iou_bbox2(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    eps: float = 1e-12,
) -> float:
    inter = intersect_bbox2(a, b)
    inter_area = 0.0 if inter is None else area_bbox2(*inter)
    union_area = area_bbox2(*a) + area_bbox2(*b) - inter_area
    if union_area <= float(eps):
        return 0.0
    return inter_area / union_area

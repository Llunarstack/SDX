"""Generalized IoU of two AABBs."""

from __future__ import annotations

from utils.world.area_bbox2 import area_bbox2
from utils.world.intersect_bbox2 import intersect_bbox2
from utils.world.iou_bbox2 import iou_bbox2


def giou_bbox2(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    eps: float = 1e-12,
) -> float:
    iou = iou_bbox2(a, b, eps=eps)
    inter = intersect_bbox2(a, b)
    inter_area = 0.0 if inter is None else area_bbox2(*inter)
    union_area = area_bbox2(*a) + area_bbox2(*b) - inter_area
    enc = (
        min(float(a[0]), float(b[0])),
        min(float(a[1]), float(b[1])),
        max(float(a[2]), float(b[2])),
        max(float(a[3]), float(b[3])),
    )
    enc_area = area_bbox2(*enc)
    if enc_area <= float(eps):
        return iou
    return iou - (enc_area - union_area) / enc_area

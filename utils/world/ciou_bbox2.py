"""Complete IoU (approx) of two AABBs."""

from __future__ import annotations

import math

from utils.world.aspect_bbox2 import aspect_bbox2
from utils.world.diou_bbox2 import diou_bbox2
from utils.world.iou_bbox2 import iou_bbox2


def ciou_bbox2(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    eps: float = 1e-12,
) -> float:
    diou = diou_bbox2(a, b, eps=eps)
    iou = iou_bbox2(a, b, eps=eps)
    ar_a = aspect_bbox2(*a, eps=eps)
    ar_b = aspect_bbox2(*b, eps=eps)
    v = (4.0 / (math.pi**2)) * (math.atan(ar_a) - math.atan(ar_b)) ** 2
    alpha = v / (1.0 - iou + v + float(eps))
    return diou - alpha * v

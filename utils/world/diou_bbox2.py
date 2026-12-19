"""Distance-IoU of two AABBs."""

from __future__ import annotations

from utils.world.center_bbox2 import center_bbox2
from utils.world.diagonal_bbox2 import diagonal_bbox2
from utils.world.dist2 import dist2
from utils.world.iou_bbox2 import iou_bbox2


def diou_bbox2(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    eps: float = 1e-12,
) -> float:
    iou = iou_bbox2(a, b, eps=eps)
    ca = center_bbox2(*a)
    cb = center_bbox2(*b)
    enc = (
        min(float(a[0]), float(b[0])),
        min(float(a[1]), float(b[1])),
        max(float(a[2]), float(b[2])),
        max(float(a[3]), float(b[3])),
    )
    c2 = diagonal_bbox2(*enc) ** 2
    if c2 <= float(eps):
        return iou
    d2 = dist2(ca[0], ca[1], cb[0], cb[1]) ** 2
    return iou - d2 / c2

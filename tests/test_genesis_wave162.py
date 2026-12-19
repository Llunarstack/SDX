"""Genesis wave 162: bbox algebra."""

from __future__ import annotations

from utils.generation.bbox_ops import area, clamp_box, expand_box, intersect, iou, union


def test_bbox_ops():
    a = (0, 0, 10, 10)
    b = (5, 5, 15, 15)
    assert area(a) == 100
    assert intersect(a, b) == (5, 5, 10, 10)
    assert abs(iou(a, b) - (25 / 175)) < 1e-6
    assert union(a, b) == (0, 0, 15, 15)
    assert clamp_box((-2, -2, 50, 8), width=20, height=10) == (0, 0, 20, 8)
    assert expand_box((5, 5, 10, 10), pad=2, width=20, height=20) == (3, 3, 12, 12)

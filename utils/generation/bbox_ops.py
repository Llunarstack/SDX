"""Axis-aligned bbox algebra for ObjectSpace / proof detectors."""

from __future__ import annotations

BBox = tuple[int, int, int, int]  # x0,y0,x1,y1 exclusive or inclusive-right — treat as half-open


def area(box: BBox) -> int:
    x0, y0, x1, y1 = box
    return max(0, x1 - x0) * max(0, y1 - y0)


def intersect(a: BBox, b: BBox) -> BBox | None:
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def iou(a: BBox, b: BBox) -> float:
    inter = intersect(a, b)
    if inter is None:
        return 0.0
    ua = area(a) + area(b) - area(inter)
    return float(area(inter) / ua) if ua else 0.0


def union(a: BBox, b: BBox) -> BBox:
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def clamp_box(box: BBox, *, width: int, height: int) -> BBox:
    x0, y0, x1, y1 = box
    x0 = min(max(0, x0), width)
    x1 = min(max(0, x1), width)
    y0 = min(max(0, y0), height)
    y1 = min(max(0, y1), height)
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    return (x0, y0, x1, y1)


def expand_box(box: BBox, *, pad: int, width: int, height: int) -> BBox:
    x0, y0, x1, y1 = box
    return clamp_box((x0 - pad, y0 - pad, x1 + pad, y1 + pad), width=width, height=height)

"""Intersection AABB or None if empty."""

from __future__ import annotations


def intersect_bbox2(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> tuple[float, float, float, float] | None:
    minx = max(float(a[0]), float(b[0]))
    miny = max(float(a[1]), float(b[1]))
    maxx = min(float(a[2]), float(b[2]))
    maxy = min(float(a[3]), float(b[3]))
    if maxx < minx or maxy < miny:
        return None
    return minx, miny, maxx, maxy

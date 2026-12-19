"""Clamp 2D point into AABB."""

from __future__ import annotations


def clamp_point_bbox2(
    minx: float, miny: float, maxx: float, maxy: float, x: float, y: float
) -> tuple[float, float]:
    return (
        max(float(minx), min(float(maxx), float(x))),
        max(float(miny), min(float(maxy), float(y))),
    )

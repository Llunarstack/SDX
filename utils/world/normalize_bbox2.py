"""Ensure min<=max for each axis of AABB."""

from __future__ import annotations


def normalize_bbox2(
    minx: float, miny: float, maxx: float, maxy: float
) -> tuple[float, float, float, float]:
    return (
        min(float(minx), float(maxx)),
        min(float(miny), float(maxy)),
        max(float(minx), float(maxx)),
        max(float(miny), float(maxy)),
    )

"""Inflate AABB so both sides grow by (dx, dy)."""

from __future__ import annotations


def inflate_bbox2(
    minx: float, miny: float, maxx: float, maxy: float, dx: float, dy: float
) -> tuple[float, float, float, float]:
    return (
        float(minx) - float(dx),
        float(miny) - float(dy),
        float(maxx) + float(dx),
        float(maxy) + float(dy),
    )

"""Expand AABB to a square about its center (max side)."""

from __future__ import annotations

from utils.world.center_bbox2 import center_bbox2


def square_bbox2(minx: float, miny: float, maxx: float, maxy: float) -> tuple[float, float, float, float]:
    cx, cy = center_bbox2(minx, miny, maxx, maxy)
    side = max(float(maxx) - float(minx), float(maxy) - float(miny))
    h = 0.5 * side
    return cx - h, cy - h, cx + h, cy + h

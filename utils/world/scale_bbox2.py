"""Scale AABB about its center by factor."""

from __future__ import annotations

from utils.world.center_bbox2 import center_bbox2


def scale_bbox2(
    minx: float, miny: float, maxx: float, maxy: float, factor: float
) -> tuple[float, float, float, float]:
    cx, cy = center_bbox2(minx, miny, maxx, maxy)
    f = float(factor)
    hw = 0.5 * (float(maxx) - float(minx)) * f
    hh = 0.5 * (float(maxy) - float(miny)) * f
    return cx - hw, cy - hh, cx + hw, cy + hh

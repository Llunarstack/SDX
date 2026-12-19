"""Center of bbox (minx,miny,maxx,maxy)."""

from __future__ import annotations


def center_bbox2(minx: float, miny: float, maxx: float, maxy: float) -> tuple[float, float]:
    return 0.5 * (float(minx) + float(maxx)), 0.5 * (float(miny) + float(maxy))

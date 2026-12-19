"""Area of axis-aligned bbox (minx,miny,maxx,maxy)."""

from __future__ import annotations


def area_bbox2(minx: float, miny: float, maxx: float, maxy: float) -> float:
    w = max(0.0, float(maxx) - float(minx))
    h = max(0.0, float(maxy) - float(miny))
    return w * h

"""Expand bbox by padding on all sides."""

from __future__ import annotations


def expand_bbox2(
    minx: float, miny: float, maxx: float, maxy: float, pad: float
) -> tuple[float, float, float, float]:
    p = float(pad)
    return float(minx) - p, float(miny) - p, float(maxx) + p, float(maxy) + p

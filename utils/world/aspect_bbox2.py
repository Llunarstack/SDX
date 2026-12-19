"""Aspect ratio width/height of AABB (0 if empty height)."""

from __future__ import annotations


def aspect_bbox2(minx: float, miny: float, maxx: float, maxy: float, eps: float = 1e-12) -> float:
    w = max(0.0, float(maxx) - float(minx))
    h = max(0.0, float(maxy) - float(miny))
    if h <= float(eps):
        return 0.0
    return w / h

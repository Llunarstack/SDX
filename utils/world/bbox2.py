"""Axis-aligned bbox from two 2D points as (minx,miny,maxx,maxy)."""

from __future__ import annotations


def bbox2(ax: float, ay: float, bx: float, by: float) -> tuple[float, float, float, float]:
    return (
        min(float(ax), float(bx)),
        min(float(ay), float(by)),
        max(float(ax), float(bx)),
        max(float(ay), float(by)),
    )

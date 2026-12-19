"""True if two AABBs intersect (inclusive edges)."""

from __future__ import annotations


def intersects_bbox2(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> bool:
    aminx, aminy, amaxx, amaxy = a
    bminx, bminy, bmaxx, bmaxy = b
    return not (
        float(amaxx) < float(bminx)
        or float(bmaxx) < float(aminx)
        or float(amaxy) < float(bminy)
        or float(bmaxy) < float(aminy)
    )

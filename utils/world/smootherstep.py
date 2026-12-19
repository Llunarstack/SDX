"""Ken Perlin smootherstep between edges."""

from __future__ import annotations

from utils.world.clamp01 import clamp01
from utils.world.inv_lerp import inv_lerp


def smootherstep(edge0: float, edge1: float, x: float) -> float:
    t = clamp01(inv_lerp(edge0, edge1, x))
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)

"""Hermite smoothstep between edges."""

from __future__ import annotations

from utils.world.clamp01 import clamp01
from utils.world.inv_lerp import inv_lerp


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = clamp01(inv_lerp(edge0, edge1, x))
    return t * t * (3.0 - 2.0 * t)

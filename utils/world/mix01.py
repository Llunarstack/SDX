"""Linear mix with t in [0,1] (clamped)."""

from __future__ import annotations

from utils.world.lerp_clamped import lerp_clamped


def mix01(a: float, b: float, t: float) -> float:
    return lerp_clamped(a, b, t)

"""Lerp with t clamped to [0,1]."""

from __future__ import annotations

from utils.world.clamp01f import clamp01f


def lerp_clamped(a: float, b: float, t: float) -> float:
    u = clamp01f(t)
    return float(a) + (float(b) - float(a)) * u

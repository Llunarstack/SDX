"""Smoothstep on [0,1] input (Hermite)."""

from __future__ import annotations

from utils.world.clamp01f import clamp01f


def smoothstep01(t: float) -> float:
    x = clamp01f(t)
    return x * x * (3.0 - 2.0 * x)

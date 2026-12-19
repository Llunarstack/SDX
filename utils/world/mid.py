"""Midpoint of two numbers."""

from __future__ import annotations

from utils.world.lerp import lerp


def mid(a: float, b: float) -> float:
    return lerp(a, b, 0.5)

"""Alias for clamp01f."""

from __future__ import annotations

from utils.world.clamp01f import clamp01f


def saturate01(value: float) -> float:
    return clamp01f(value)

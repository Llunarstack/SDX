"""Saturate (clamp) to [0,1]."""

from __future__ import annotations

from utils.world.clamp import clamp


def saturate(value: float) -> float:
    return clamp(value, 0.0, 1.0)

"""Inverse lerp clamped to [0,1]."""

from __future__ import annotations

from utils.world.clamp01f import clamp01f


def inverse_lerp_clamped(a: float, b: float, value: float) -> float:
    span = float(b) - float(a)
    if span == 0.0:
        return 0.0
    return clamp01f((float(value) - float(a)) / span)

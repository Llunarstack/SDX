"""Sawtooth period-1 in [0,1)."""

from __future__ import annotations

from utils.world.mod_positive import mod_positive


def sawtooth(x: float) -> float:
    return mod_positive(float(x), 1.0)

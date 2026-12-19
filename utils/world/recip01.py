"""1/x with zero → 0 guard (alias of inverse default 0)."""

from __future__ import annotations

from utils.world.inverse import inverse


def recip01(value: float) -> float:
    return inverse(value, default=0.0)

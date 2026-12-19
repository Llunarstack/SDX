"""Alias for inverse()."""

from __future__ import annotations

from utils.world.inverse import inverse


def reciprocal(value: float, *, default: float = 0.0) -> float:
    return inverse(value, default=default)

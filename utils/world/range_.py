"""Numeric range (max - min)."""

from __future__ import annotations

from collections.abc import Iterable

from utils.world.minmax import minmax


def range_(values: Iterable[float]) -> float:
    lo, hi = minmax(values)
    return hi - lo

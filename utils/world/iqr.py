"""Interquartile range."""

from __future__ import annotations

from collections.abc import Iterable

from utils.world.percentile import percentile


def iqr(values: Iterable[float]) -> float:
    vals = list(values)
    return percentile(vals, 75) - percentile(vals, 25)

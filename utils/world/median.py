"""Median of an iterable of floats."""

from __future__ import annotations

from collections.abc import Iterable


def median(values: Iterable[float]) -> float:
    vals = sorted(float(v) for v in values)
    if not vals:
        raise ValueError("median() arg is an empty sequence")
    n = len(vals)
    mid = n // 2
    if n % 2:
        return vals[mid]
    return 0.5 * (vals[mid - 1] + vals[mid])

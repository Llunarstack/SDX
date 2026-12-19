"""Arithmetic mean of an iterable of floats."""

from __future__ import annotations

from collections.abc import Iterable


def avg(values: Iterable[float]) -> float:
    total = 0.0
    n = 0
    for v in values:
        total += float(v)
        n += 1
    if n == 0:
        raise ValueError("avg() arg is an empty sequence")
    return total / n

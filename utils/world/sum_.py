"""Sum of an iterable of floats (named sum_ to avoid shadowing builtin)."""

from __future__ import annotations

from collections.abc import Iterable


def sum_(values: Iterable[float]) -> float:
    total = 0.0
    for v in values:
        total += float(v)
    return total

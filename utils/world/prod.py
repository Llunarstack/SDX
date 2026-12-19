"""Product of an iterable of floats."""

from __future__ import annotations

from collections.abc import Iterable


def prod(values: Iterable[float]) -> float:
    p = 1.0
    for v in values:
        p *= float(v)
    return p

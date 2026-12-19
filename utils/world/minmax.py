"""Return (min, max) of an iterable of floats."""

from __future__ import annotations

from collections.abc import Iterable


def minmax(values: Iterable[float]) -> tuple[float, float]:
    it = iter(values)
    try:
        first = float(next(it))
    except StopIteration as e:
        raise ValueError("minmax() arg is an empty sequence") from e
    lo = hi = first
    for v in it:
        fv = float(v)
        if fv < lo:
            lo = fv
        if fv > hi:
            hi = fv
    return lo, hi

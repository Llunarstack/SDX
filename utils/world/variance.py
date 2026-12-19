"""Population variance of an iterable of floats."""

from __future__ import annotations

from collections.abc import Iterable

from utils.world.avg import avg


def variance(values: Iterable[float]) -> float:
    vals = [float(v) for v in values]
    if not vals:
        raise ValueError("variance() arg is an empty sequence")
    m = avg(vals)
    return sum((v - m) ** 2 for v in vals) / len(vals)

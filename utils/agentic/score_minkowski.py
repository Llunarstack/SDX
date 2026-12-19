"""Minkowski distance of order p."""

from __future__ import annotations

from collections.abc import Sequence


def score_minkowski(a: Sequence[float], b: Sequence[float], p: float = 3.0) -> float:
    aa = [float(x) for x in a]
    bb = [float(x) for x in b]
    if len(aa) != len(bb):
        raise ValueError("score vectors length mismatch")
    order = float(p)
    if order <= 0.0:
        raise ValueError("p must be > 0")
    if not aa:
        return 0.0
    return sum(abs(x - y) ** order for x, y in zip(aa, bb, strict=True)) ** (1.0 / order)

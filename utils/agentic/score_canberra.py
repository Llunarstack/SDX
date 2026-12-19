"""Canberra distance between score vectors."""

from __future__ import annotations

from collections.abc import Sequence


def score_canberra(a: Sequence[float], b: Sequence[float], eps: float = 1e-12) -> float:
    aa = [float(x) for x in a]
    bb = [float(x) for x in b]
    if len(aa) != len(bb):
        raise ValueError("score vectors length mismatch")
    total = 0.0
    for x, y in zip(aa, bb, strict=True):
        den = abs(x) + abs(y)
        if den <= float(eps):
            continue
        total += abs(x - y) / den
    return total

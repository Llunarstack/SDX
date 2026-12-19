"""Bray-Curtis distance between score vectors."""

from __future__ import annotations

from collections.abc import Sequence


def score_braycurtis(a: Sequence[float], b: Sequence[float], eps: float = 1e-12) -> float:
    aa = [float(x) for x in a]
    bb = [float(x) for x in b]
    if len(aa) != len(bb):
        raise ValueError("score vectors length mismatch")
    if not aa:
        return 0.0
    num = sum(abs(x - y) for x, y in zip(aa, bb, strict=True))
    den = sum(abs(x) + abs(y) for x, y in zip(aa, bb, strict=True))
    if den <= float(eps):
        return 0.0
    return num / den

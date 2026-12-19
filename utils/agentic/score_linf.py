"""L-inf distance between two equal-length score vectors."""

from __future__ import annotations

from collections.abc import Sequence


def score_linf(a: Sequence[float], b: Sequence[float]) -> float:
    aa = [float(x) for x in a]
    bb = [float(x) for x in b]
    if len(aa) != len(bb):
        raise ValueError("score vectors length mismatch")
    if not aa:
        return 0.0
    return max(abs(x - y) for x, y in zip(aa, bb, strict=True))

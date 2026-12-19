"""L1 distance between two equal-length score vectors."""

from __future__ import annotations

from collections.abc import Sequence


def score_l1(a: Sequence[float], b: Sequence[float]) -> float:
    aa = [float(x) for x in a]
    bb = [float(x) for x in b]
    if len(aa) != len(bb):
        raise ValueError("score vectors length mismatch")
    return sum(abs(x - y) for x, y in zip(aa, bb, strict=True))

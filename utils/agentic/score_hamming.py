"""Hamming distance after thresholding scores at thresh."""

from __future__ import annotations

from collections.abc import Sequence


def score_hamming(a: Sequence[float], b: Sequence[float], thresh: float = 0.5) -> int:
    aa = [float(x) for x in a]
    bb = [float(x) for x in b]
    if len(aa) != len(bb):
        raise ValueError("score vectors length mismatch")
    t = float(thresh)
    return sum(1 for x, y in zip(aa, bb, strict=True) if (x >= t) != (y >= t))

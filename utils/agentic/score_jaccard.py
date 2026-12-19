"""Jaccard similarity after thresholding to boolean sets."""

from __future__ import annotations

from collections.abc import Sequence


def score_jaccard(a: Sequence[float], b: Sequence[float], thresh: float = 0.5) -> float:
    aa = [float(x) >= float(thresh) for x in a]
    bb = [float(x) >= float(thresh) for x in b]
    if len(aa) != len(bb):
        raise ValueError("score vectors length mismatch")
    if not aa:
        return 0.0
    inter = sum(1 for x, y in zip(aa, bb, strict=True) if x and y)
    union = sum(1 for x, y in zip(aa, bb, strict=True) if x or y)
    if union == 0:
        return 1.0
    return inter / float(union)

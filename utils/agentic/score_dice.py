"""Dice coefficient after thresholding."""

from __future__ import annotations

from collections.abc import Sequence


def score_dice(a: Sequence[float], b: Sequence[float], thresh: float = 0.5) -> float:
    aa = [float(x) >= float(thresh) for x in a]
    bb = [float(x) >= float(thresh) for x in b]
    if len(aa) != len(bb):
        raise ValueError("score vectors length mismatch")
    if not aa:
        return 0.0
    inter = sum(1 for x, y in zip(aa, bb, strict=True) if x and y)
    total = sum(1 for x in aa if x) + sum(1 for y in bb if y)
    if total == 0:
        return 1.0
    return 2.0 * inter / float(total)

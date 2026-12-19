"""Median of rubric scores."""

from __future__ import annotations

from collections.abc import Sequence


def score_median(scores: Sequence[float]) -> float:
    vals = sorted(float(s) for s in scores)
    n = len(vals)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return vals[mid]
    return 0.5 * (vals[mid - 1] + vals[mid])

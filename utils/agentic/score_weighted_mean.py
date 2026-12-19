"""Weighted mean of scores."""

from __future__ import annotations

from collections.abc import Sequence


def score_weighted_mean(scores: Sequence[float], weights: Sequence[float]) -> float:
    s = [float(x) for x in scores]
    w = [float(x) for x in weights]
    if len(s) != len(w):
        raise ValueError("scores and weights length mismatch")
    if not s:
        return 0.0
    total_w = sum(w)
    if total_w == 0.0:
        return 0.0
    return sum(a * b for a, b in zip(s, w, strict=True)) / total_w

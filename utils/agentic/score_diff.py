"""Consecutive differences of scores."""

from __future__ import annotations

from collections.abc import Sequence


def score_diff(scores: Sequence[float]) -> list[float]:
    vals = [float(s) for s in scores]
    return [vals[i + 1] - vals[i] for i in range(len(vals) - 1)]

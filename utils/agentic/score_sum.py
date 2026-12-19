"""Sum of scores."""

from __future__ import annotations

from collections.abc import Sequence


def score_sum(scores: Sequence[float]) -> float:
    return sum(float(s) for s in scores)

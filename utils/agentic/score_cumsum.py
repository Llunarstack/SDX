"""Cumulative sum of scores."""

from __future__ import annotations

from collections.abc import Sequence


def score_cumsum(scores: Sequence[float]) -> list[float]:
    out: list[float] = []
    total = 0.0
    for s in scores:
        total += float(s)
        out.append(total)
    return out

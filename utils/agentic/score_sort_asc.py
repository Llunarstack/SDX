"""Scores sorted ascending."""

from __future__ import annotations

from collections.abc import Sequence


def score_sort_asc(scores: Sequence[float]) -> list[float]:
    return sorted(float(s) for s in scores)

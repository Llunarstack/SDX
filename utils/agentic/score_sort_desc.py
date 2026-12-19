"""Scores sorted descending."""

from __future__ import annotations

from collections.abc import Sequence


def score_sort_desc(scores: Sequence[float]) -> list[float]:
    return sorted((float(s) for s in scores), reverse=True)

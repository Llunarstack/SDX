"""Rank candidate scores descending and return indices."""

from __future__ import annotations

from collections.abc import Sequence


def rank_candidates(scores: Sequence[float]) -> list[int]:
    return sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)

"""Alias for L2 distance."""

from __future__ import annotations

from collections.abc import Sequence

from utils.agentic.score_l2 import score_l2


def score_euclidean(a: Sequence[float], b: Sequence[float]) -> float:
    return score_l2(a, b)

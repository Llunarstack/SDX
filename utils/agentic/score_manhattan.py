"""Alias for L1 distance."""

from __future__ import annotations

from collections.abc import Sequence

from utils.agentic.score_l1 import score_l1


def score_manhattan(a: Sequence[float], b: Sequence[float]) -> float:
    return score_l1(a, b)

"""Correlation distance = 1 - pearson."""

from __future__ import annotations

from collections.abc import Sequence

from utils.agentic.score_pearson import score_pearson


def score_correlation_distance(a: Sequence[float], b: Sequence[float]) -> float:
    return 1.0 - score_pearson(a, b)

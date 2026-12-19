"""Cosine distance = 1 - cosine similarity."""

from __future__ import annotations

from collections.abc import Sequence

from utils.agentic.score_cosine import score_cosine


def score_cosine_distance(a: Sequence[float], b: Sequence[float]) -> float:
    return 1.0 - score_cosine(a, b)

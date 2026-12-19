"""Alias for L-inf distance."""

from __future__ import annotations

from collections.abc import Sequence

from utils.agentic.score_linf import score_linf


def score_chebyshev(a: Sequence[float], b: Sequence[float]) -> float:
    return score_linf(a, b)

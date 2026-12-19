"""Chebyshev (L-inf) norm of a score vector."""

from __future__ import annotations

from typing import Sequence


def score_chebyshev_norm(scores: Sequence[float]) -> float:
    vals = [abs(float(s)) for s in scores]
    return max(vals) if vals else 0.0

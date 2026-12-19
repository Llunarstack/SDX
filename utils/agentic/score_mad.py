"""Median absolute deviation of scores."""

from __future__ import annotations

from collections.abc import Sequence

from utils.agentic.score_median import score_median


def score_mad(scores: Sequence[float]) -> float:
    vals = [float(s) for s in scores]
    if not vals:
        return 0.0
    med = score_median(vals)
    return score_median([abs(v - med) for v in vals])

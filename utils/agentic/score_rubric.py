"""Simple weighted rubric scorer for creative council loops."""

from __future__ import annotations

from collections.abc import Mapping


def score_rubric(scores: Mapping[str, float], weights: Mapping[str, float] | None = None) -> float:
    """Return weighted mean of criterion scores in [0,1] (clamped)."""
    if not scores:
        return 0.0
    w = dict(weights or {})
    total_w = 0.0
    total = 0.0
    for key, value in scores.items():
        weight = float(w.get(key, 1.0))
        total_w += weight
        total += weight * float(min(1.0, max(0.0, value)))
    if total_w <= 0:
        return 0.0
    return total / total_w

"""Index of maximum score (first on ties)."""

from __future__ import annotations

from collections.abc import Sequence


def score_argmax(scores: Sequence[float]) -> int:
    vals = [float(s) for s in scores]
    if not vals:
        raise ValueError("scores must be non-empty")
    best = max(vals)
    return vals.index(best)

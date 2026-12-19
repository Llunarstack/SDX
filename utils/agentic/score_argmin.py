"""Index of minimum score (first on ties)."""

from __future__ import annotations

from collections.abc import Sequence


def score_argmin(scores: Sequence[float]) -> int:
    vals = [float(s) for s in scores]
    if not vals:
        raise ValueError("scores must be non-empty")
    best = min(vals)
    return vals.index(best)

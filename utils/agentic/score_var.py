"""Population variance of scores."""

from __future__ import annotations

from collections.abc import Sequence

from utils.agentic.score_mean import score_mean


def score_var(scores: Sequence[float]) -> float:
    vals = [float(s) for s in scores]
    if not vals:
        return 0.0
    m = score_mean(vals)
    return sum((v - m) ** 2 for v in vals) / float(len(vals))

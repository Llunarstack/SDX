"""Mean of the top-k scores."""

from __future__ import annotations

from collections.abc import Sequence

from utils.agentic.score_mean import score_mean


def score_topk_mean(scores: Sequence[float], k: int) -> float:
    vals = sorted((float(s) for s in scores), reverse=True)
    n = max(0, int(k))
    if n == 0 or not vals:
        return 0.0
    return score_mean(vals[:n])

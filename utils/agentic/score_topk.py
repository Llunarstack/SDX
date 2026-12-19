"""Return the top-k scores descending."""

from __future__ import annotations

from collections.abc import Sequence


def score_topk(scores: Sequence[float], k: int) -> list[float]:
    vals = sorted((float(s) for s in scores), reverse=True)
    n = max(0, int(k))
    return vals[:n]

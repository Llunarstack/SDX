"""Min-max normalize scores to [0,1]."""

from __future__ import annotations

from collections.abc import Sequence

from utils.agentic.score_max import score_max
from utils.agentic.score_min import score_min


def score_normalize01(scores: Sequence[float]) -> list[float]:
    vals = [float(s) for s in scores]
    if not vals:
        return []
    lo, hi = score_min(vals), score_max(vals)
    if hi <= lo:
        return [0.0 for _ in vals]
    return [(v - lo) / (hi - lo) for v in vals]

"""Score range: max - min."""

from __future__ import annotations

from collections.abc import Sequence

from utils.agentic.score_max import score_max
from utils.agentic.score_min import score_min


def score_range(scores: Sequence[float]) -> float:
    vals = list(scores)
    if not vals:
        return 0.0
    return score_max(vals) - score_min(vals)

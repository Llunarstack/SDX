"""Max of rubric scores."""

from __future__ import annotations

from collections.abc import Sequence


def score_max(scores: Sequence[float]) -> float:
    vals = [float(s) for s in scores]
    if not vals:
        return 0.0
    return max(vals)

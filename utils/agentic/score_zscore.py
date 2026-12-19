"""Z-score normalize scores (population)."""

from __future__ import annotations

import math
from collections.abc import Sequence

from utils.agentic.score_mean import score_mean
from utils.agentic.score_var import score_var


def score_zscore(scores: Sequence[float], eps: float = 1e-12) -> list[float]:
    vals = [float(s) for s in scores]
    if not vals:
        return []
    m = score_mean(vals)
    s = math.sqrt(score_var(vals))
    if s <= float(eps):
        return [0.0 for _ in vals]
    return [(v - m) / s for v in vals]

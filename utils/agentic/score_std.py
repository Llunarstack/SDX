"""Population std of rubric scores."""

from __future__ import annotations

import math
from collections.abc import Sequence

from utils.agentic.score_mean import score_mean


def score_std(scores: Sequence[float]) -> float:
    vals = [float(s) for s in scores]
    if len(vals) < 2:
        return 0.0
    m = score_mean(vals)
    var = sum((v - m) ** 2 for v in vals) / float(len(vals))
    return math.sqrt(var)

"""Geometric mean of non-negative scores."""

from __future__ import annotations

import math
from collections.abc import Sequence


def score_geometric_mean(scores: Sequence[float]) -> float:
    vals = [float(s) for s in scores]
    if not vals:
        return 0.0
    if any(v < 0.0 for v in vals):
        return 0.0
    if any(v == 0.0 for v in vals):
        return 0.0
    return math.exp(sum(math.log(v) for v in vals) / float(len(vals)))

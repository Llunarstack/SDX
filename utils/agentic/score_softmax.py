"""Softmax over scores."""

from __future__ import annotations

import math
from collections.abc import Sequence


def score_softmax(scores: Sequence[float]) -> list[float]:
    vals = [float(s) for s in scores]
    if not vals:
        return []
    m = max(vals)
    exps = [math.exp(v - m) for v in vals]
    total = sum(exps)
    if total == 0.0:
        return [0.0 for _ in vals]
    return [e / total for e in exps]

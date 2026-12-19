"""Fraction of scores >= threshold."""

from __future__ import annotations

from collections.abc import Sequence


def score_pass_rate(scores: Sequence[float], threshold: float = 0.5) -> float:
    vals = [float(s) for s in scores]
    if not vals:
        return 0.0
    thr = float(threshold)
    return sum(1 for v in vals if v >= thr) / float(len(vals))

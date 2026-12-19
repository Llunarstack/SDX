"""Consecutive ratios next/prev with eps floor."""

from __future__ import annotations

from collections.abc import Sequence


def score_ratio(scores: Sequence[float], eps: float = 1e-12) -> list[float]:
    vals = [float(s) for s in scores]
    out: list[float] = []
    for i in range(len(vals) - 1):
        den = vals[i] if abs(vals[i]) > float(eps) else float(eps)
        out.append(vals[i + 1] / den)
    return out

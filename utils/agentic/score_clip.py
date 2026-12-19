"""Clip scores into [lo, hi]."""

from __future__ import annotations

from collections.abc import Sequence


def score_clip(scores: Sequence[float], lo: float = 0.0, hi: float = 1.0) -> list[float]:
    a, b = float(lo), float(hi)
    if a > b:
        a, b = b, a
    return [max(a, min(b, float(s))) for s in scores]

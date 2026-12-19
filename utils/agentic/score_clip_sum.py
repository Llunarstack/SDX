"""Sum of scores clipped to [lo, hi]."""

from __future__ import annotations

from collections.abc import Sequence

from utils.agentic.score_clip import score_clip


def score_clip_sum(scores: Sequence[float], lo: float = 0.0, hi: float = 1.0) -> float:
    return sum(score_clip(scores, lo=lo, hi=hi))

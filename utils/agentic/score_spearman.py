"""Spearman rank correlation of two score vectors."""

from __future__ import annotations

from collections.abc import Sequence

from pipelines.video.rank_frames import rank_frames

from utils.agentic.score_pearson import score_pearson


def score_spearman(a: Sequence[float], b: Sequence[float]) -> float:
    aa = [float(x) for x in a]
    bb = [float(x) for x in b]
    if len(aa) != len(bb):
        raise ValueError("score vectors length mismatch")
    if len(aa) < 2:
        return 0.0
    ra = [float(r) for r in rank_frames(aa)]
    rb = [float(r) for r in rank_frames(bb)]
    return score_pearson(ra, rb)

"""Tanimoto / Jaccard on continuous scores (dot / (|a|^2+|b|^2-dot))."""

from __future__ import annotations

from collections.abc import Sequence

from utils.agentic.score_dot import score_dot


def score_tanimoto(a: Sequence[float], b: Sequence[float], eps: float = 1e-12) -> float:
    aa = [float(x) for x in a]
    bb = [float(x) for x in b]
    if len(aa) != len(bb):
        raise ValueError("score vectors length mismatch")
    if not aa:
        return 0.0
    dot = score_dot(aa, bb)
    na2 = sum(x * x for x in aa)
    nb2 = sum(y * y for y in bb)
    den = na2 + nb2 - dot
    if abs(den) <= float(eps):
        return 0.0
    return dot / den

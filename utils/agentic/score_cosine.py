"""Cosine similarity of two score vectors."""

from __future__ import annotations

import math
from collections.abc import Sequence


def score_cosine(a: Sequence[float], b: Sequence[float], eps: float = 1e-12) -> float:
    aa = [float(x) for x in a]
    bb = [float(x) for x in b]
    if len(aa) != len(bb):
        raise ValueError("score vectors length mismatch")
    if not aa:
        return 0.0
    dot = sum(x * y for x, y in zip(aa, bb, strict=True))
    na = math.sqrt(sum(x * x for x in aa))
    nb = math.sqrt(sum(y * y for y in bb))
    if na <= float(eps) or nb <= float(eps):
        return 0.0
    return dot / (na * nb)

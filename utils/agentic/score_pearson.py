"""Pearson correlation of two score vectors."""

from __future__ import annotations

import math
from collections.abc import Sequence

from utils.agentic.score_mean import score_mean


def score_pearson(a: Sequence[float], b: Sequence[float], eps: float = 1e-12) -> float:
    aa = [float(x) for x in a]
    bb = [float(x) for x in b]
    if len(aa) != len(bb):
        raise ValueError("score vectors length mismatch")
    n = len(aa)
    if n < 2:
        return 0.0
    ma, mb = score_mean(aa), score_mean(bb)
    num = sum((x - ma) * (y - mb) for x, y in zip(aa, bb, strict=True))
    da = math.sqrt(sum((x - ma) ** 2 for x in aa))
    db = math.sqrt(sum((y - mb) ** 2 for y in bb))
    if da <= float(eps) or db <= float(eps):
        return 0.0
    return num / (da * db)

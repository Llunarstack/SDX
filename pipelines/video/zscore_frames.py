"""Z-score numeric frames (population)."""

from __future__ import annotations

import math
from collections.abc import Sequence


def zscore_frames(frames: Sequence[float], eps: float = 1e-12) -> list[float]:
    vals = [float(x) for x in frames]
    n = len(vals)
    if n == 0:
        return []
    m = sum(vals) / float(n)
    var = sum((v - m) ** 2 for v in vals) / float(n)
    s = math.sqrt(var)
    if s <= float(eps):
        return [0.0 for _ in vals]
    return [(v - m) / s for v in vals]

"""L2 distance between two equal-length score vectors."""

from __future__ import annotations

import math
from collections.abc import Sequence


def score_l2(a: Sequence[float], b: Sequence[float]) -> float:
    aa = [float(x) for x in a]
    bb = [float(x) for x in b]
    if len(aa) != len(bb):
        raise ValueError("score vectors length mismatch")
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(aa, bb, strict=True)))

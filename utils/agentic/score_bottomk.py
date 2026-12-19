"""Return the bottom-k scores ascending."""

from __future__ import annotations

from collections.abc import Sequence


def score_bottomk(scores: Sequence[float], k: int) -> list[float]:
    vals = sorted(float(s) for s in scores)
    n = max(0, int(k))
    return vals[:n]

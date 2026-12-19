"""EMA of scores."""

from __future__ import annotations

from collections.abc import Sequence


def score_ema(scores: Sequence[float], alpha: float = 0.5) -> list[float]:
    a = max(0.0, min(1.0, float(alpha)))
    out: list[float] = []
    prev: float | None = None
    for s in scores:
        v = float(s)
        prev = v if prev is None else a * v + (1.0 - a) * prev
        out.append(prev)
    return out

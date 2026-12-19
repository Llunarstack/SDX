"""IQR of rubric scores."""

from __future__ import annotations

from collections.abc import Sequence


def score_iqr(scores: Sequence[float]) -> float:
    vals = sorted(float(s) for s in scores)
    n = len(vals)
    if n < 2:
        return 0.0

    # simple percentile via linear index
    def pct(p: float) -> float:
        idx = (n - 1) * p / 100.0
        lo = int(idx)
        hi = min(lo + 1, n - 1)
        t = idx - lo
        return vals[lo] * (1.0 - t) + vals[hi] * t

    return pct(75.0) - pct(25.0)

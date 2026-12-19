"""Percentile of numeric frames."""

from __future__ import annotations

from collections.abc import Sequence


def percentile_frames(frames: Sequence[float], q: float) -> float:
    vals = sorted(float(x) for x in frames)
    n = len(vals)
    if n == 0:
        return 0.0
    qq = max(0.0, min(100.0, float(q)))
    idx = (n - 1) * qq / 100.0
    lo = int(idx)
    hi = min(lo + 1, n - 1)
    t = idx - lo
    return vals[lo] * (1.0 - t) + vals[hi] * t

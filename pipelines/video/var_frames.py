"""Population variance of numeric frames."""

from __future__ import annotations

from collections.abc import Sequence


def var_frames(frames: Sequence[float]) -> float:
    vals = [float(x) for x in frames]
    n = len(vals)
    if n == 0:
        return 0.0
    m = sum(vals) / float(n)
    return sum((v - m) ** 2 for v in vals) / float(n)

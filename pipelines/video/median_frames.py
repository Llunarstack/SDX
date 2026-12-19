"""Median of numeric frames."""

from __future__ import annotations

from collections.abc import Sequence


def median_frames(frames: Sequence[float]) -> float:
    vals = sorted(float(x) for x in frames)
    n = len(vals)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return vals[mid]
    return 0.5 * (vals[mid - 1] + vals[mid])

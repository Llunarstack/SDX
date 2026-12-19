"""Quantize numeric frames into n levels in [0,1] domain."""

from __future__ import annotations

from collections.abc import Sequence


def quantize_levels(frames: Sequence[float], levels: int) -> list[float]:
    n = int(levels)
    if n < 2:
        raise ValueError("levels must be >= 2")
    out: list[float] = []
    for x in frames:
        v = max(0.0, min(1.0, float(x)))
        q = round(v * (n - 1)) / float(n - 1)
        out.append(q)
    return out

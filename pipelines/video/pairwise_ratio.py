"""Consecutive ratios next/prev (0-safe)."""

from __future__ import annotations

from collections.abc import Sequence


def pairwise_ratio(frames: Sequence[float], eps: float = 1e-12) -> list[float]:
    vals = [float(x) for x in frames]
    out: list[float] = []
    for i in range(len(vals) - 1):
        den = vals[i] if abs(vals[i]) > float(eps) else float(eps)
        out.append(vals[i + 1] / den)
    return out

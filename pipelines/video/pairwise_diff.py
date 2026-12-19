"""Numeric consecutive differences."""

from __future__ import annotations

from collections.abc import Sequence


def pairwise_diff(frames: Sequence[float]) -> list[float]:
    vals = [float(x) for x in frames]
    return [vals[i + 1] - vals[i] for i in range(len(vals) - 1)]

"""Inclusive running sum over numeric frames."""

from __future__ import annotations

from collections.abc import Sequence


def running_sum(frames: Sequence[float]) -> list[float]:
    out: list[float] = []
    total = 0.0
    for x in frames:
        total += float(x)
        out.append(total)
    return out

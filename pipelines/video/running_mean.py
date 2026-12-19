"""Inclusive running mean over numeric frames."""

from __future__ import annotations

from collections.abc import Sequence


def running_mean(frames: Sequence[float]) -> list[float]:
    out: list[float] = []
    total = 0.0
    for i, x in enumerate(frames, start=1):
        total += float(x)
        out.append(total / float(i))
    return out

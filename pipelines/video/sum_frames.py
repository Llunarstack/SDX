"""Sum of numeric frames."""

from __future__ import annotations

from collections.abc import Sequence


def sum_frames(frames: Sequence[float]) -> float:
    return sum(float(x) for x in frames)

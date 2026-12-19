"""Sum of squares energy of numeric frames."""

from __future__ import annotations

from collections.abc import Sequence


def energy_frames(frames: Sequence[float]) -> float:
    return sum(float(x) * float(x) for x in frames)

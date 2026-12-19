"""Square numeric frames."""

from __future__ import annotations

from collections.abc import Sequence


def square_frames(frames: Sequence[float]) -> list[float]:
    return [float(x) * float(x) for x in frames]

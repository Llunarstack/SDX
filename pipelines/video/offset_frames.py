"""Add a constant offset to numeric frames."""

from __future__ import annotations

from collections.abc import Sequence


def offset_frames(frames: Sequence[float], offset: float) -> list[float]:
    o = float(offset)
    return [float(x) + o for x in frames]

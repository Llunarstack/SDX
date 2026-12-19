"""Multiply numeric frames by scale."""

from __future__ import annotations

from collections.abc import Sequence


def scale_frames(frames: Sequence[float], scale: float) -> list[float]:
    s = float(scale)
    return [float(x) * s for x in frames]

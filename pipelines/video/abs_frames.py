"""Absolute value of numeric frames."""

from __future__ import annotations

from collections.abc import Sequence


def abs_frames(frames: Sequence[float]) -> list[float]:
    return [abs(float(x)) for x in frames]

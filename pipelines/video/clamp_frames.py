"""Clamp numeric frames into [lo, hi]."""

from __future__ import annotations

from collections.abc import Sequence


def clamp_frames(frames: Sequence[float], lo: float = 0.0, hi: float = 1.0) -> list[float]:
    a, b = float(lo), float(hi)
    if a > b:
        a, b = b, a
    return [max(a, min(b, float(x))) for x in frames]

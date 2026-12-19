"""Subtract mean from numeric frames."""

from __future__ import annotations

from collections.abc import Sequence


def center_frames(frames: Sequence[float]) -> list[float]:
    vals = [float(x) for x in frames]
    if not vals:
        return []
    m = sum(vals) / float(len(vals))
    return [v - m for v in vals]

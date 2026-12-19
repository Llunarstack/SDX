"""Return (min, max) of numeric frames."""

from __future__ import annotations

from collections.abc import Sequence


def min_max_frames(frames: Sequence[float]) -> tuple[float, float]:
    vals = [float(x) for x in frames]
    if not vals:
        raise ValueError("frames must be non-empty")
    return min(vals), max(vals)

"""Mean of numeric frames."""

from __future__ import annotations

from collections.abc import Sequence


def mean_frames(frames: Sequence[float]) -> float:
    vals = [float(x) for x in frames]
    if not vals:
        return 0.0
    return sum(vals) / float(len(vals))

"""Min-max normalize numeric frames to [0,1]."""

from __future__ import annotations

from collections.abc import Sequence

from pipelines.video.min_max_frames import min_max_frames


def normalize01_frames(frames: Sequence[float]) -> list[float]:
    vals = [float(x) for x in frames]
    if not vals:
        return []
    lo, hi = min_max_frames(vals)
    if hi <= lo:
        return [0.0 for _ in vals]
    return [(v - lo) / (hi - lo) for v in vals]

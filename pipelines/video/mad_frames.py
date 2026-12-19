"""MAD of numeric frames."""

from __future__ import annotations

from collections.abc import Sequence

from pipelines.video.median_frames import median_frames


def mad_frames(frames: Sequence[float]) -> float:
    vals = [float(x) for x in frames]
    if not vals:
        return 0.0
    med = median_frames(vals)
    return median_frames([abs(v - med) for v in vals])

"""IQR of numeric frames."""

from __future__ import annotations

from collections.abc import Sequence

from pipelines.video.percentile_frames import percentile_frames


def iqr_frames(frames: Sequence[float]) -> float:
    return percentile_frames(frames, 75) - percentile_frames(frames, 25)

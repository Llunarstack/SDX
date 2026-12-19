"""Sliding window mean over numeric frames."""

from __future__ import annotations

from collections.abc import Sequence

from pipelines.video.sliding_reduce import sliding_reduce


def window_mean(frames: Sequence[float], size: int) -> list[float]:
    return [
        float(v) / float(size)
        for v in sliding_reduce([float(x) for x in frames], size, sum)
    ]

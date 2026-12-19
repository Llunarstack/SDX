"""Median ignoring non-finite values."""

from __future__ import annotations

import math
from collections.abc import Sequence

from pipelines.video.median_frames import median_frames


def safe_median_frames(frames: Sequence[float]) -> float:
    vals = [float(x) for x in frames if math.isfinite(float(x))]
    return median_frames(vals)

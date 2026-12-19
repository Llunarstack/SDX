"""MAD ignoring non-finite values."""

from __future__ import annotations

import math
from collections.abc import Sequence

from pipelines.video.mad_frames import mad_frames


def safe_mad_frames(frames: Sequence[float]) -> float:
    vals = [float(x) for x in frames if math.isfinite(float(x))]
    return mad_frames(vals)

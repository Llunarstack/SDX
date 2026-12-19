"""Variance ignoring non-finite values."""

from __future__ import annotations

import math
from collections.abc import Sequence

from pipelines.video.var_frames import var_frames


def safe_var_frames(frames: Sequence[float]) -> float:
    vals = [float(x) for x in frames if math.isfinite(float(x))]
    return var_frames(vals)

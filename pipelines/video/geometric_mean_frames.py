"""Geometric mean of non-negative numeric frames."""

from __future__ import annotations

import math
from collections.abc import Sequence


def geometric_mean_frames(frames: Sequence[float]) -> float:
    vals = [float(x) for x in frames]
    if not vals:
        return 0.0
    if any(v < 0.0 for v in vals):
        return 0.0
    if any(v == 0.0 for v in vals):
        return 0.0
    return math.exp(sum(math.log(v) for v in vals) / float(len(vals)))

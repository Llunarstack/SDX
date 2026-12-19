"""Mean ignoring non-finite values."""

from __future__ import annotations

import math
from collections.abc import Sequence


def height_safe_mean(frames: Sequence[float]) -> float:
    vals = [float(x) for x in frames if math.isfinite(float(x))]
    if not vals:
        return 0.0
    return sum(vals) / float(len(vals))

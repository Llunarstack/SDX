"""Sum ignoring non-finite values."""

from __future__ import annotations

import math
from collections.abc import Sequence


def safe_sum_frames(frames: Sequence[float]) -> float:
    return sum(float(x) for x in frames if math.isfinite(float(x)))

"""Count finite numeric frames."""

from __future__ import annotations

import math
from collections.abc import Sequence


def finite_count_frames(frames: Sequence[float]) -> int:
    return sum(1 for x in frames if math.isfinite(float(x)))

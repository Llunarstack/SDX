"""Non-negative square root of numeric frames."""

from __future__ import annotations

import math
from collections.abc import Sequence


def sqrt_frames(frames: Sequence[float]) -> list[float]:
    out: list[float] = []
    for x in frames:
        v = float(x)
        out.append(math.sqrt(v) if v > 0.0 else 0.0)
    return out

"""log1p of non-negative numeric frames."""

from __future__ import annotations

import math
from collections.abc import Sequence


def log1p_frames(frames: Sequence[float]) -> list[float]:
    out: list[float] = []
    for x in frames:
        v = max(0.0, float(x))
        out.append(math.log1p(v))
    return out

"""exp of numeric frames (clamped input to avoid overflow)."""

from __future__ import annotations

import math
from collections.abc import Sequence


def exp_frames(frames: Sequence[float], clamp: float = 20.0) -> list[float]:
    c = abs(float(clamp))
    return [math.exp(max(-c, min(c, float(x)))) for x in frames]

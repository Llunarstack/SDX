"""True if the sign bit is set (negative, including -0.0)."""

from __future__ import annotations

import math


def signbit(value: float) -> bool:
    return math.copysign(1.0, float(value)) < 0.0

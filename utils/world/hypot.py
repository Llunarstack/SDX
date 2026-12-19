"""2D hypotenuse without overflow surprises."""

from __future__ import annotations

import math


def hypot(x: float, y: float) -> float:
    return float(math.hypot(x, y))

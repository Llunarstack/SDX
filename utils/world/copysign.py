"""Copy sign of y onto magnitude of x."""

from __future__ import annotations

import math


def copysign(x: float, y: float) -> float:
    return math.copysign(float(x), float(y))

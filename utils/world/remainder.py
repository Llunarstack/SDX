"""IEEE remainder."""

from __future__ import annotations

import math


def remainder(x: float, y: float) -> float:
    return float(math.remainder(float(x), float(y)))

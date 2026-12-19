"""Floor division for floats via math.floor."""

from __future__ import annotations

import math


def floor_div(a: float, b: float) -> float:
    return math.floor(float(a) / float(b))

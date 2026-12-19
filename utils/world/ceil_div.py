"""Ceiling division for floats via math.ceil."""

from __future__ import annotations

import math


def ceil_div(a: float, b: float) -> float:
    return math.ceil(float(a) / float(b))

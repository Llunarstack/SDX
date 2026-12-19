"""NaN check."""

from __future__ import annotations

import math


def isnan(value: float) -> bool:
    return math.isnan(float(value))

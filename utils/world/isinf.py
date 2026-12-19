"""Infinity check."""

from __future__ import annotations

import math


def isinf(value: float) -> bool:
    return math.isinf(float(value))

"""Finite float check for JSON / manifest sanitization."""

from __future__ import annotations

import math


def isfinite(value: float) -> bool:
    return math.isfinite(float(value))

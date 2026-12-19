"""Logistic sigmoid."""

from __future__ import annotations

import math


def sigmoid(x: float) -> float:
    v = float(x)
    if v >= 0:
        return 1.0 / (1.0 + math.exp(-v))
    e = math.exp(v)
    return e / (1.0 + e)

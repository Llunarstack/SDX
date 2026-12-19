"""Softplus: log(1+exp(x)) stable form."""

from __future__ import annotations

import math


def softplus(x: float) -> float:
    v = float(x)
    if v > 20.0:
        return v
    if v < -20.0:
        return math.exp(v)
    return math.log1p(math.exp(v))

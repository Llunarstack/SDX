"""Normalized sinc: sin(pi x)/(pi x), 1 at 0."""

from __future__ import annotations

import math


def sinc(x: float) -> float:
    v = float(x)
    if abs(v) < 1e-12:
        return 1.0
    px = math.pi * v
    return math.sin(px) / px

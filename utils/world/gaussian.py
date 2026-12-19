"""Unnormalized 1D Gaussian: exp(-0.5*((x-mu)/sigma)^2)."""

from __future__ import annotations

import math


def gaussian(x: float, mu: float = 0.0, sigma: float = 1.0) -> float:
    s = float(sigma)
    if s <= 0.0:
        raise ValueError("sigma must be > 0")
    z = (float(x) - float(mu)) / s
    return math.exp(-0.5 * z * z)

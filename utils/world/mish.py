"""Mish activation: x * tanh(softplus(x))."""

from __future__ import annotations

import math

from utils.world.softplus import softplus


def mish(x: float) -> float:
    v = float(x)
    return v * math.tanh(softplus(v))

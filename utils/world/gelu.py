"""Gaussian Error Linear Unit (tanh approx)."""

from __future__ import annotations

import math


def gelu(x: float) -> float:
    v = float(x)
    return 0.5 * v * (1.0 + math.tanh(math.sqrt(2.0 / math.pi) * (v + 0.044715 * v * v * v)))

"""Gamma function via math.gamma."""

from __future__ import annotations

import math


def gamma_fn(value: float) -> float:
    return math.gamma(float(value))

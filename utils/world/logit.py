"""Logit (inverse sigmoid) with eps clamp."""

from __future__ import annotations

import math


def logit(p: float, eps: float = 1e-12) -> float:
    v = min(max(float(p), float(eps)), 1.0 - float(eps))
    return math.log(v / (1.0 - v))

"""Near-zero check."""

from __future__ import annotations


def almost_zero(value: float, *, eps: float = 1e-9) -> bool:
    return abs(float(value)) <= float(eps)

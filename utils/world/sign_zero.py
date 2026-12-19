"""Sign with explicit zero (returns -1, 0, or 1)."""

from __future__ import annotations


def sign_zero(value: float) -> int:
    v = float(value)
    if v > 0:
        return 1
    if v < 0:
        return -1
    return 0

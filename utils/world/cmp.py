"""Three-way compare: -1, 0, 1."""

from __future__ import annotations


def cmp(a: float, b: float) -> int:
    x, y = float(a), float(b)
    if x < y:
        return -1
    if x > y:
        return 1
    return 0

"""Near-equality check for floats."""

from __future__ import annotations


def nearly_equal(a: float, b: float, *, eps: float = 1e-9) -> bool:
    return abs(float(a) - float(b)) <= float(eps)

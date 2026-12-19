"""Float almost-equal helper for tests and conservation checks."""

from __future__ import annotations


def almost_equal(a: float, b: float, *, rel: float = 1e-5, abs_: float = 1e-8) -> bool:
    return abs(float(a) - float(b)) <= max(abs_, rel * max(abs(float(a)), abs(float(b))))

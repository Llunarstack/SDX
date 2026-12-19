"""Positive modulo: result always in [0, b)."""

from __future__ import annotations


def mod_positive(a: float, b: float) -> float:
    bb = float(b)
    if bb == 0.0:
        raise ZeroDivisionError("b must be non-zero")
    r = float(a) % bb
    return r if r >= 0.0 else r + abs(bb)

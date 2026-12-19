"""Fractional part mapped into [0,1)."""

from __future__ import annotations


def fract01(value: float) -> float:
    return float(value) % 1.0

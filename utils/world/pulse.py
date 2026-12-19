"""Rectangular pulse: 1 on [lo, hi], else 0."""

from __future__ import annotations


def pulse(lo: float, hi: float, x: float) -> float:
    v = float(x)
    return 1.0 if float(lo) <= v <= float(hi) else 0.0

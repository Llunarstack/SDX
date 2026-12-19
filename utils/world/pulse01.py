"""Rectangular pulse 1 inside [lo, hi], else 0."""

from __future__ import annotations


def pulse01(value: float, lo: float, hi: float) -> float:
    v = float(value)
    return 1.0 if float(lo) <= v <= float(hi) else 0.0

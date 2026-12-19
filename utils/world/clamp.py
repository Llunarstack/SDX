"""Clamp numeric values into [lo, hi]."""

from __future__ import annotations


def clamp(value: float, lo: float, hi: float) -> float:
    if lo > hi:
        lo, hi = hi, lo
    return float(min(hi, max(lo, value)))

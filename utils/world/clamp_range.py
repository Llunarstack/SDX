"""Clamp into an arbitrary [lo, hi] float range."""

from __future__ import annotations


def clamp_range(value: float, lo: float, hi: float) -> float:
    return max(float(lo), min(float(hi), float(value)))

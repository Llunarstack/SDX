"""Clamp a percentage to [0, 100]."""

from __future__ import annotations


def percent_clamp(value: float) -> float:
    return max(0.0, min(100.0, float(value)))

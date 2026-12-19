"""Clamp float into [0, 1]."""

from __future__ import annotations


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))

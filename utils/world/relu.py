"""Rectified linear unit."""

from __future__ import annotations


def relu(x: float) -> float:
    v = float(x)
    return v if v > 0.0 else 0.0

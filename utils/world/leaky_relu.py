"""Leaky ReLU."""

from __future__ import annotations


def leaky_relu(x: float, alpha: float = 0.01) -> float:
    v = float(x)
    return v if v > 0.0 else float(alpha) * v

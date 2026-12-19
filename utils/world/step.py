"""Unit step: 0 if x < edge else 1."""

from __future__ import annotations


def step(edge: float, x: float) -> float:
    return 0.0 if float(x) < float(edge) else 1.0

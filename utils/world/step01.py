"""Heaviside step returning 0 or 1 for float edge."""

from __future__ import annotations


def step01(edge: float, value: float) -> float:
    return 1.0 if float(value) >= float(edge) else 0.0

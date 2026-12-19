"""Quantize a float to nearest step."""

from __future__ import annotations


def quantize(value: float, step: float) -> float:
    s = float(step)
    if s == 0.0:
        return float(value)
    return round(float(value) / s) * s

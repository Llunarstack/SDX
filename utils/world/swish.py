"""Swish / SiLU: x * sigmoid(x)."""

from __future__ import annotations

from utils.world.sigmoid import sigmoid


def swish(x: float) -> float:
    v = float(x)
    return v * sigmoid(v)

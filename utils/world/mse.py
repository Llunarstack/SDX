"""Mean squared error between two scalars as (pred-target)^2."""

from __future__ import annotations


def mse(pred: float, target: float) -> float:
    d = float(pred) - float(target)
    return d * d

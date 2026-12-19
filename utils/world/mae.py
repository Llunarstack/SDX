"""Mean absolute error |pred-target|."""

from __future__ import annotations


def mae(pred: float, target: float) -> float:
    return abs(float(pred) - float(target))

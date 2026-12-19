"""Hinge loss max(0, 1 - y*pred) for labels in {-1,+1}."""

from __future__ import annotations


def hinge(y: float, pred: float) -> float:
    return max(0.0, 1.0 - float(y) * float(pred))

"""Wrap a value into [0,1)."""

from __future__ import annotations

from utils.world.mod import mod


def wrap01(value: float) -> float:
    return mod(float(value), 1.0)

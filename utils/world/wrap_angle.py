"""Wrap angle in degrees to (-180, 180]."""

from __future__ import annotations


def wrap_angle(deg: float) -> float:
    x = (float(deg) + 180.0) % 360.0 - 180.0
    if x <= -180.0:
        return 180.0
    return x

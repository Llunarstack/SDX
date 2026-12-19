"""Degree ↔ radian helpers."""

from __future__ import annotations

import math


def deg2rad(deg: float) -> float:
    return float(deg) * math.pi / 180.0


def rad2deg(rad: float) -> float:
    return float(rad) * 180.0 / math.pi

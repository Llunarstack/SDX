"""Normalize degrees to [0, 360)."""

from __future__ import annotations


def deg_mod(deg: float) -> float:
    return float(deg) % 360.0

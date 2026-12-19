"""Alias for sign_zero returning float."""

from __future__ import annotations

from utils.world.sign_zero import sign_zero


def signum(value: float) -> float:
    return float(sign_zero(value))

"""Wrap float into [0,1)."""

from __future__ import annotations


def wrap01f(value: float) -> float:
    return float(value) % 1.0

"""Inclusive range membership check."""

from __future__ import annotations


def in_range(value: float, lo: float, hi: float) -> bool:
    return float(lo) <= float(value) <= float(hi)

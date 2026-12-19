"""Percentage helpers."""

from __future__ import annotations


def percent_of(part: float, whole: float) -> float:
    if float(whole) == 0.0:
        return 0.0
    return 100.0 * float(part) / float(whole)


def of_percent(pct: float, whole: float) -> float:
    return float(whole) * float(pct) / 100.0

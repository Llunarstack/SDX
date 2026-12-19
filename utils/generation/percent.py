"""Format fractions as percent strings for reports."""

from __future__ import annotations


def percent(x: float, *, digits: int = 1) -> str:
    return f"{100.0 * float(x):.{digits}f}%"

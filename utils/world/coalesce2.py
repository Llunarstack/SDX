"""Return first non-None of two values."""

from __future__ import annotations

from typing import TypeVar

T = TypeVar("T")


def coalesce2(a: T | None, b: T | None) -> T | None:
    return a if a is not None else b

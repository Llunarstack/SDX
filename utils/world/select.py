"""Select a if cond else b."""

from __future__ import annotations

from typing import TypeVar

T = TypeVar("T")


def select(cond: bool, a: T, b: T) -> T:
    return a if cond else b

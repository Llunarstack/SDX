"""Take first N items from an iterable."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TypeVar

T = TypeVar("T")


def take(items: Iterable[T], n: int) -> list[T]:
    out: list[T] = []
    if n <= 0:
        return out
    for i, item in enumerate(items):
        if i >= n:
            break
        out.append(item)
    return out


def take_last(items: Iterable[T], n: int) -> list[T]:
    """Materialize then return the last ``n`` items (``n<=0`` → empty)."""
    if n <= 0:
        return []
    seq = list(items)
    return seq[-n:]

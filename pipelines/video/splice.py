"""Splice insert sequence B into A at index."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def splice(a: Sequence[T], index: int, b: Sequence[T]) -> list[T]:
    items = list(a)
    i = max(0, min(int(index), len(items)))
    return items[:i] + list(b) + items[i:]

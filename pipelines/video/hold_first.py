"""Prepend N copies of the first frame."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def hold_first(frames: Sequence[T], count: int) -> list[T]:
    items = list(frames)
    if not items:
        return []
    n = max(0, int(count))
    return [items[0]] * n + items

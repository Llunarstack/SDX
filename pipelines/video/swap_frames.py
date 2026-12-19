"""Swap two frame indices."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def swap_frames(frames: Sequence[T], i: int, j: int) -> list[T]:
    items = list(frames)
    if not items:
        return []
    n = len(items)
    a = max(0, min(int(i), n - 1))
    b = max(0, min(int(j), n - 1))
    items[a], items[b] = items[b], items[a]
    return items

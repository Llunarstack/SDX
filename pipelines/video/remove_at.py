"""Remove frame at index."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def remove_at(frames: Sequence[T], index: int) -> list[T]:
    items = list(frames)
    if not items:
        return []
    i = max(0, min(int(index), len(items) - 1))
    return items[:i] + items[i + 1 :]

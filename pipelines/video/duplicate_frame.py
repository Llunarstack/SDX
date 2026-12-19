"""Duplicate frame at index (insert a copy after it)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def duplicate_frame(frames: Sequence[T], index: int) -> list[T]:
    items = list(frames)
    if not items:
        return []
    i = max(0, min(int(index), len(items) - 1))
    return items[: i + 1] + [items[i]] + items[i + 1 :]

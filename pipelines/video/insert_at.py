"""Insert a frame or list of frames at index without replacing."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def insert_at(frames: Sequence[T], index: int, item: T | list[T]) -> list[T]:
    items = list(frames)
    i = max(0, min(int(index), len(items)))
    addition: list[T] = list(item) if isinstance(item, list) else [item]
    return items[:i] + addition + items[i:]

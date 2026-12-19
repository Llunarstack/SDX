"""Overwrite a single index with a new frame."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def overwrite_at(frames: Sequence[T], index: int, frame: T) -> list[T]:
    items = list(frames)
    if not items:
        return [frame]
    i = max(0, min(int(index), len(items) - 1))
    items[i] = frame
    return items

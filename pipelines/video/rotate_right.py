"""Rotate frame list right by k positions."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def rotate_right(frames: Sequence[T], k: int = 1) -> list[T]:
    items = list(frames)
    if not items:
        return []
    n = len(items)
    shift = int(k) % n
    return items[-shift:] + items[:-shift] if shift else items

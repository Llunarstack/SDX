"""True if frames are sorted by key (or natural order)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

T = TypeVar("T")


def is_sorted(frames: Sequence[T], key: Callable[[T], object] | None = None) -> bool:
    items = list(frames)
    return items == sorted(items, key=key)

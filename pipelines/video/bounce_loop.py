"""Full bounce: forward then reverse excluding endpoints duplication."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def bounce_loop(frames: Sequence[T]) -> list[T]:
    items = list(frames)
    if len(items) < 2:
        return items
    return items + list(reversed(items[1:-1]))

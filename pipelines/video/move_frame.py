"""Move frame from src index to dst index."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def move_frame(frames: Sequence[T], src: int, dst: int) -> list[T]:
    items = list(frames)
    if not items:
        return []
    n = len(items)
    s = max(0, min(int(src), n - 1))
    frame = items.pop(s)
    d = max(0, min(int(dst), len(items)))
    items.insert(d, frame)
    return items

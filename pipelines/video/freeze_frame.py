"""Insert a freeze (hold) of frame at index for N copies."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def freeze_frame(frames: Sequence[T], index: int, hold: int) -> list[T]:
    items = list(frames)
    if not items:
        return []
    i = max(0, min(int(index), len(items) - 1))
    n = max(0, int(hold))
    return items[: i + 1] + [items[i]] * n + items[i + 1 :]

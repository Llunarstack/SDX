"""Split sequence into head/tail at index (tail starts at index)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def cut_on_index(frames: Sequence[T], index: int) -> tuple[list[T], list[T]]:
    items = list(frames)
    i = max(0, min(int(index), len(items)))
    return items[:i], items[i:]

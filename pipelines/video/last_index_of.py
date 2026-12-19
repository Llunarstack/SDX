"""Last index matching predicate, or -1."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

T = TypeVar("T")


def last_index_of(frames: Sequence[T], pred: Callable[[T], bool]) -> int:
    for i in range(len(frames) - 1, -1, -1):
        if pred(frames[i]):
            return i
    return -1

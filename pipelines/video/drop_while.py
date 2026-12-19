"""Drop frames while predicate holds, then keep the rest."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

T = TypeVar("T")


def drop_while(frames: Sequence[T], pred: Callable[[T], bool]) -> list[T]:
    items = list(frames)
    i = 0
    while i < len(items) and pred(items[i]):
        i += 1
    return items[i:]

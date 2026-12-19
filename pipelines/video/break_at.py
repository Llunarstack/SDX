"""Split into prefix before first match and the rest (match included in rest)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

T = TypeVar("T")


def break_at(frames: Sequence[T], pred: Callable[[T], bool]) -> tuple[list[T], list[T]]:
    items = list(frames)
    for i, f in enumerate(items):
        if pred(f):
            return items[:i], items[i:]
    return items, []

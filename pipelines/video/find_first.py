"""Find first frame matching predicate, or None."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

T = TypeVar("T")


def find_first(frames: Sequence[T], pred: Callable[[T], bool]) -> T | None:
    for f in frames:
        if pred(f):
            return f
    return None

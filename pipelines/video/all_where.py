"""True if all frames match predicate."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

T = TypeVar("T")


def all_where(frames: Sequence[T], pred: Callable[[T], bool]) -> bool:
    return all(pred(f) for f in frames)

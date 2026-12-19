"""Count frames matching a predicate."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

T = TypeVar("T")


def count_where(frames: Sequence[T], pred: Callable[[T], bool]) -> int:
    return sum(1 for f in frames if pred(f))

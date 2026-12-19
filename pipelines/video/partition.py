"""Split frames into (matching, rest) by predicate."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

T = TypeVar("T")


def partition(frames: Sequence[T], pred: Callable[[T], bool]) -> tuple[list[T], list[T]]:
    yes: list[T] = []
    no: list[T] = []
    for f in frames:
        (yes if pred(f) else no).append(f)
    return yes, no

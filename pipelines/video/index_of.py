"""Index of first matching frame, or -1."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

T = TypeVar("T")


def index_of(frames: Sequence[T], pred: Callable[[T], bool]) -> int:
    for i, f in enumerate(frames):
        if pred(f):
            return i
    return -1

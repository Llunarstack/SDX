"""True if any frame matches predicate."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

T = TypeVar("T")


def any_where(frames: Sequence[T], pred: Callable[[T], bool]) -> bool:
    return any(pred(f) for f in frames)

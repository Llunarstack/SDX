"""Keep frames where predicate is true."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

T = TypeVar("T")


def filter_frames(frames: Sequence[T], pred: Callable[[T], bool]) -> list[T]:
    return [f for f in frames if pred(f)]

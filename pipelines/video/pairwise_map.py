"""Map over consecutive pairs (f0,f1), (f1,f2), ..."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

T = TypeVar("T")
R = TypeVar("R")


def pairwise_map(frames: Sequence[T], fn: Callable[[T, T], R]) -> list[R]:
    items = list(frames)
    return [fn(items[i], items[i + 1]) for i in range(len(items) - 1)]

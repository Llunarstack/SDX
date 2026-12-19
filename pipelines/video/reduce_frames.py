"""Reduce frames with a binary operator (fold/left)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

T = TypeVar("T")


def reduce_frames(frames: Sequence[T], fn: Callable[[T, T], T]) -> T:
    items = list(frames)
    if not items:
        raise ValueError("frames must be non-empty")
    acc = items[0]
    for item in items[1:]:
        acc = fn(acc, item)
    return acc

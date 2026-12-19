"""Drop the last N frames from a sequence."""

from __future__ import annotations

from typing import TypeVar

T = TypeVar("T")


def drop_last(frames: list[T], n: int = 1) -> list[T]:
    if n < 0:
        raise ValueError("n must be >= 0")
    if n == 0:
        return list(frames)
    if n >= len(frames):
        return []
    return list(frames[:-n])

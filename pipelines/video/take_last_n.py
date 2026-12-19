"""Take the last n frames."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def take_last_n(frames: Sequence[T], n: int) -> list[T]:
    if n < 0:
        raise ValueError("n must be >= 0")
    if n == 0:
        return []
    return list(frames[-n:])

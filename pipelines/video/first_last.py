"""Return (first, last) frames."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def first_last(frames: Sequence[T]) -> tuple[T, T]:
    if not frames:
        raise ValueError("frames must be non-empty")
    return frames[0], frames[-1]

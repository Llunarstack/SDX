"""Return frame at index or None if out of range."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def nth_frame(frames: Sequence[T], index: int) -> T | None:
    if index < 0 or index >= len(frames):
        return None
    return frames[index]

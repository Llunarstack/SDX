"""Return the middle frame (lower median index)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def middle(frames: Sequence[T]) -> T | None:
    if not frames:
        return None
    return frames[len(frames) // 2]

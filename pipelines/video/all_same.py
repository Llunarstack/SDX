"""True if all frames compare equal."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def all_same(frames: Sequence[T]) -> bool:
    if not frames:
        return True
    first = frames[0]
    return all(f == first for f in frames)

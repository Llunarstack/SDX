"""Return a reversed copy of frames."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def reversed_copy(frames: Sequence[T]) -> list[T]:
    return list(reversed(frames))

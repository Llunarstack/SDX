"""Return the first frame or None."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def first_frame(frames: Sequence[T]) -> T | None:
    return frames[0] if frames else None

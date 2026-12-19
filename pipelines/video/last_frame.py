"""Return the last frame or None."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def last_frame(frames: Sequence[T]) -> T | None:
    return frames[-1] if frames else None

"""Apply a callable to each frame."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

T = TypeVar("T")
U = TypeVar("U")


def map_frames(frames: Sequence[T], fn: Callable[[T], U]) -> list[U]:
    return [fn(f) for f in frames]

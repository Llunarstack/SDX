"""Return frames sorted by a key function."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

T = TypeVar("T")


def sorted_frames(frames: Sequence[T], key: Callable[[T], object] | None = None) -> list[T]:
    return sorted(frames, key=key)

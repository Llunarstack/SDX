"""Split frames into fixed-size chunks (last may be short)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def chunk_frames(frames: Sequence[T], size: int) -> list[list[T]]:
    if size < 1:
        raise ValueError("size must be >= 1")
    items = list(frames)
    return [items[i : i + size] for i in range(0, len(items), size)]

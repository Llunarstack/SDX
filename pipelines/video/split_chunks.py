"""Split a frame sequence into fixed-size chunks."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def split_chunks(frames: Sequence[T], size: int) -> list[list[T]]:
    n = max(1, int(size))
    items = list(frames)
    return [items[i : i + n] for i in range(0, len(items), n)]

"""Sliding windows of size k over frames."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def windows(frames: Sequence[T], k: int) -> list[list[T]]:
    size = max(1, int(k))
    items = list(frames)
    if len(items) < size:
        return []
    return [items[i : i + size] for i in range(0, len(items) - size + 1)]

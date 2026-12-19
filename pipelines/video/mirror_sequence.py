"""Append a reversed copy (excluding the last frame) for a bounce loop."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def mirror_sequence(frames: Sequence[T]) -> list[T]:
    items = list(frames)
    if len(items) < 2:
        return items
    return items + list(reversed(items[1:-1]))

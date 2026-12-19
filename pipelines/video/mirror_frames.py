"""Append reversed middle (ping-pong without duplicating ends)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def mirror_frames(frames: Sequence[T]) -> list[T]:
    items = list(frames)
    if len(items) <= 1:
        return items
    return items + list(reversed(items[1:-1]))

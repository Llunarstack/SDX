"""Extend sequence by holding the last frame N times."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def hold_last(frames: Sequence[T], count: int) -> list[T]:
    items = list(frames)
    if not items:
        return []
    n = max(0, int(count))
    return items + [items[-1]] * n

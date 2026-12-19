"""Slice a frame list by start/stop indices."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def take_slice(frames: Sequence[T], start: int = 0, stop: int | None = None) -> list[T]:
    n = len(frames)
    s = max(0, int(start))
    e = n if stop is None else min(n, int(stop))
    if e < s:
        return []
    return list(frames[s:e])

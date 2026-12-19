"""Extract frames[start:stop] (copy)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def extract_range(frames: Sequence[T], start: int, stop: int | None = None) -> list[T]:
    items = list(frames)
    s = max(0, int(start))
    e = len(items) if stop is None else max(s, min(len(items), int(stop)))
    return items[s:e]

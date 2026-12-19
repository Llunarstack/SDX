"""Replace frames[start:stop] with replacement sequence."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def replace_range(frames: Sequence[T], start: int, stop: int, replacement: Sequence[T]) -> list[T]:
    items = list(frames)
    s = max(0, int(start))
    e = max(s, min(len(items), int(stop)))
    return items[:s] + list(replacement) + items[e:]

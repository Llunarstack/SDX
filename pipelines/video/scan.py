"""Inclusive scan (prefix reduce) over frames."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

T = TypeVar("T")


def scan(frames: Sequence[T], fn: Callable[[T, T], T]) -> list[T]:
    items = list(frames)
    if not items:
        return []
    out = [items[0]]
    for item in items[1:]:
        out.append(fn(out[-1], item))
    return out

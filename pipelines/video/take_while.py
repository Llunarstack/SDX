"""Take frames while predicate holds."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

T = TypeVar("T")


def take_while(frames: Sequence[T], pred: Callable[[T], bool]) -> list[T]:
    out: list[T] = []
    for f in frames:
        if not pred(f):
            break
        out.append(f)
    return out

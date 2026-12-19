"""Remove consecutive duplicate frames by identity or equality."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def dedupe_adjacent(frames: Sequence[T]) -> list[T]:
    out: list[T] = []
    for frame in frames:
        if not out or out[-1] != frame:
            out.append(frame)
    return out

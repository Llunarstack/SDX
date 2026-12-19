"""Repeat an entire frame sequence N times."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def repeat_sequence(frames: Sequence[T], times: int) -> list[T]:
    n = max(0, int(times))
    items = list(frames)
    out: list[T] = []
    for _ in range(n):
        out.extend(items)
    return out

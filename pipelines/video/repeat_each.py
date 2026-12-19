"""Repeat each frame k times in place."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def repeat_each(frames: Sequence[T], k: int) -> list[T]:
    n = max(0, int(k))
    out: list[T] = []
    for f in frames:
        out.extend([f] * n)
    return out

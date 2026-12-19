"""Last n frames."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def tail(frames: Sequence[T], n: int) -> list[T]:
    k = max(0, int(n))
    if k == 0:
        return []
    return list(frames[-k:])

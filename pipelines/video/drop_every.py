"""Drop every Nth frame (keep others)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def drop_every(frames: Sequence[T], n: int) -> list[T]:
    step = max(1, int(n))
    return [f for i, f in enumerate(frames) if (i + 1) % step != 0]

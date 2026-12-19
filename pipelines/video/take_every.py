"""Keep every Nth frame (opposite of drop_every)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def take_every(frames: Sequence[T], n: int) -> list[T]:
    step = max(1, int(n))
    return [f for i, f in enumerate(frames) if i % step == 0]

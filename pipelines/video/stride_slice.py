"""Take every nth frame starting at offset."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def stride_slice(frames: Sequence[T], step: int, start: int = 0) -> list[T]:
    if step < 1:
        raise ValueError("step must be >= 1")
    return list(frames[start::step])

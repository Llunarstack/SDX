"""True if any frame equals item."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def contains(frames: Sequence[T], item: T) -> bool:
    return item in frames

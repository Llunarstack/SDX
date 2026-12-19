"""Raise if sequence empty; otherwise return list copy."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def ensure_nonempty(frames: Sequence[T]) -> list[T]:
    items = list(frames)
    if not items:
        raise ValueError("frames must be non-empty")
    return items

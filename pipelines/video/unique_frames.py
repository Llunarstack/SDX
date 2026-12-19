"""Deduplicate frames preserving order (equality-based)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def unique_frames(frames: Sequence[T]) -> list[T]:
    out: list[T] = []
    seen: list[T] = []
    for f in frames:
        if f not in seen:
            seen.append(f)
            out.append(f)
    return out

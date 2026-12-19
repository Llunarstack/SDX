"""Chunk frames into consecutive pairs (drop trailing singleton)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def chunk_pairs(frames: Sequence[T]) -> list[tuple[T, T]]:
    items = list(frames)
    return [(items[i], items[i + 1]) for i in range(0, len(items) - 1, 2)]

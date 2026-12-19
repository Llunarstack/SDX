"""Swap each consecutive pair: ABCD → BAD C (B,A,D,C)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def reverse_pairs(frames: Sequence[T]) -> list[T]:
    items = list(frames)
    out: list[T] = []
    for i in range(0, len(items), 2):
        if i + 1 < len(items):
            out.extend([items[i + 1], items[i]])
        else:
            out.append(items[i])
    return out

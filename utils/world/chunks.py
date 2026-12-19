"""Chunk a sequence into fixed-size batches."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from typing import TypeVar

T = TypeVar("T")


def chunks(items: Sequence[T], size: int) -> Iterator[Sequence[T]]:
    if size <= 0:
        raise ValueError("size must be positive")
    for i in range(0, len(items), size):
        yield items[i : i + size]


def chunked_list(items: Iterable[T], size: int) -> list[list[T]]:
    seq = list(items)
    return [list(c) for c in chunks(seq, size)]

"""Round-robin merge multiple frame lists."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def round_robin(*seqs: Sequence[T]) -> list[T]:
    lists = [list(s) for s in seqs]
    out: list[T] = []
    while any(lists):
        for lst in lists:
            if lst:
                out.append(lst.pop(0))
    return out

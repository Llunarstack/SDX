"""Group consecutive frames by key (run-length groups)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

T = TypeVar("T")
K = TypeVar("K")


def group_by(frames: Sequence[T], key: Callable[[T], K]) -> list[tuple[K, list[T]]]:
    items = list(frames)
    if not items:
        return []
    out: list[tuple[K, list[T]]] = []
    cur_key = key(items[0])
    bucket = [items[0]]
    for f in items[1:]:
        k = key(f)
        if k == cur_key:
            bucket.append(f)
        else:
            out.append((cur_key, bucket))
            cur_key = k
            bucket = [f]
    out.append((cur_key, bucket))
    return out

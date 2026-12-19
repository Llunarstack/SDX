"""Uniformly sample K frames from a sequence."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def sample_uniform(frames: Sequence[T], k: int) -> list[T]:
    items = list(frames)
    n = len(items)
    kk = max(0, int(k))
    if kk == 0 or n == 0:
        return []
    if kk >= n:
        return items
    if kk == 1:
        return [items[n // 2]]
    idxs = [round(i * (n - 1) / (kk - 1)) for i in range(kk)]
    return [items[i] for i in idxs]

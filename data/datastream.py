"""DataStream: ordered prefetch over a local file list. The GPU training loop is unchanged."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from typing import TypeVar

T = TypeVar("T")
R = TypeVar("R")


def prefetch_map(fn: Callable[[T], R], items: Iterable[T], *, workers: int = 2) -> list[R]:
    """Apply ``fn`` to ``items`` with a small thread pool, preserving order."""
    workers = max(1, int(workers))
    seq = list(items)
    if workers == 1 or len(seq) < 2:
        return [fn(item) for item in seq]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, seq))

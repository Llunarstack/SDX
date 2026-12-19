"""Reduce each sliding window of size k with fn."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

from pipelines.video.windows import windows

T = TypeVar("T")
R = TypeVar("R")


def sliding_reduce(frames: Sequence[T], k: int, fn: Callable[[Sequence[T]], R]) -> list[R]:
    return [fn(w) for w in windows(frames, k)]

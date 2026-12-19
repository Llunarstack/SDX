"""Alias for scan()."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

from pipelines.video.scan import scan

T = TypeVar("T")


def accumulate(frames: Sequence[T], fn: Callable[[T, T], T]) -> list[T]:
    return scan(frames, fn)

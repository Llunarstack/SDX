"""Alias for rotate_left."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

from pipelines.video.rotate_left import rotate_left

T = TypeVar("T")


def cycle_left(frames: Sequence[T], k: int = 1) -> list[T]:
    return rotate_left(frames, k)

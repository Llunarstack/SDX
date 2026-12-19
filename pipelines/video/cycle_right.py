"""Alias for rotate_right."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

from pipelines.video.rotate_right import rotate_right

T = TypeVar("T")


def cycle_right(frames: Sequence[T], k: int = 1) -> list[T]:
    return rotate_right(frames, k)

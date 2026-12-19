"""Count unique frames by equality."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

from pipelines.video.unique_frames import unique_frames

T = TypeVar("T")


def count_unique(frames: Sequence[T]) -> int:
    return len(unique_frames(frames))

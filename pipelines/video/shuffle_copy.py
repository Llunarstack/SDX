"""Shuffled copy with seed (alias of shuffle_frames)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

from pipelines.video.shuffle_frames import shuffle_frames

T = TypeVar("T")


def shuffle_copy(frames: Sequence[T], *, seed: int = 0) -> list[T]:
    return shuffle_frames(frames, seed=seed)

"""Enumerate frames as (index, frame) pairs."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def enumerate_frames(frames: Sequence[T], *, start: int = 0) -> list[tuple[int, T]]:
    return list(enumerate(frames, start=int(start)))

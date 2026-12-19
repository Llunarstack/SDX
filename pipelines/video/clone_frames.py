"""Shallow list copy of frames."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def clone_frames(frames: Sequence[T]) -> list[T]:
    return list(frames)

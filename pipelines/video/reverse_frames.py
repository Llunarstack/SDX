"""Reverse a frame list (play backwards)."""

from __future__ import annotations

from typing import TypeVar

T = TypeVar("T")


def reverse_frames(frames: list[T]) -> list[T]:
    return list(reversed(frames))

"""Slice a contiguous window of frames [start, start+length)."""

from __future__ import annotations

from typing import TypeVar

T = TypeVar("T")


def window_frames(frames: list[T], *, start: int = 0, length: int | None = None) -> list[T]:
    if start < 0:
        raise ValueError("start must be >= 0")
    if length is None:
        return list(frames[start:])
    if length < 0:
        raise ValueError("length must be >= 0")
    return list(frames[start : start + length])

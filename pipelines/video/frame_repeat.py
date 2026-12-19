"""Repeat each frame N times (hold / stretch timing)."""

from __future__ import annotations

from typing import TypeVar

T = TypeVar("T")


def repeat_frames(frames: list[T], *, times: int = 2) -> list[T]:
    if times < 1:
        raise ValueError("times must be >= 1")
    out: list[T] = []
    for fr in frames:
        out.extend([fr] * times)
    return out

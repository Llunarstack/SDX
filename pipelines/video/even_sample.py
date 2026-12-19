"""Evenly sample K frames from a longer sequence."""

from __future__ import annotations

from typing import TypeVar

T = TypeVar("T")


def even_sample(frames: list[T], k: int) -> list[T]:
    if k < 0:
        raise ValueError("k must be >= 0")
    if k == 0 or not frames:
        return []
    if k >= len(frames):
        return list(frames)
    if k == 1:
        return [frames[len(frames) // 2]]
    idxs = [int(round(i * (len(frames) - 1) / (k - 1))) for i in range(k)]
    return [frames[i] for i in idxs]

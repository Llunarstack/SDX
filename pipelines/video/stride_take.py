"""Take every Nth frame (temporal downsample)."""

from __future__ import annotations

from typing import TypeVar

T = TypeVar("T")


def stride_take(frames: list[T], *, stride: int = 2, offset: int = 0) -> list[T]:
    if stride < 1:
        raise ValueError("stride must be >= 1")
    if offset < 0:
        raise ValueError("offset must be >= 0")
    return list(frames[offset::stride])

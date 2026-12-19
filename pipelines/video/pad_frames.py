"""Pad a frame sequence by repeating edge frames."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def pad_frames(frames: Sequence[T], *, left: int = 0, right: int = 0) -> list[T]:
    items = list(frames)
    if not items:
        return []
    left_n = max(0, int(left))
    right_n = max(0, int(right))
    return ([items[0]] * left_n) + items + ([items[-1]] * right_n)

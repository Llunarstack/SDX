"""Expand a frame list into a ping-pong (boomerang) loop."""

from __future__ import annotations

from typing import TypeVar

T = TypeVar("T")


def ping_pong(frames: list[T], *, hold_ends: bool = False) -> list[T]:
    """``[0..n-1, n-2..1]``; empty/singleton unchanged."""
    if len(frames) <= 1:
        return list(frames)
    mid = frames if hold_ends else frames[:-1]
    back = list(reversed(frames[1:-1] if hold_ends else frames[1:]))
    return list(mid) + back

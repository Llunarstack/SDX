"""Repeat a frame sequence N full loops."""

from __future__ import annotations

from typing import TypeVar

T = TypeVar("T")


def loop_count(frames: list[T], *, loops: int = 2) -> list[T]:
    if loops < 1:
        raise ValueError("loops must be >= 1")
    out: list[T] = []
    for _ in range(loops):
        out.extend(frames)
    return out

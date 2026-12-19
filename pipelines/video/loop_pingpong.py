"""Repeat a bounce loop N times."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

from pipelines.video.bounce_loop import bounce_loop

T = TypeVar("T")


def loop_pingpong(frames: Sequence[T], times: int = 1) -> list[T]:
    unit = bounce_loop(frames)
    n = max(0, int(times))
    out: list[T] = []
    for _ in range(n):
        out.extend(unit)
    return out

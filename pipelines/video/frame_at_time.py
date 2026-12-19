"""Pick frame index from time given fps."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def frame_at_time(frames: Sequence[T], time_s: float, *, fps: float = 24.0) -> T | None:
    if not frames or fps <= 0:
        return None
    idx = int(float(time_s) * float(fps))
    if idx < 0 or idx >= len(frames):
        return None
    return frames[idx]

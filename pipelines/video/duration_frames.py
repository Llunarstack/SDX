"""Duration in seconds for a frame count at fps."""

from __future__ import annotations

from collections.abc import Sequence


def duration_frames(frames: Sequence, *, fps: float = 24.0) -> float:
    if fps <= 0:
        return 0.0
    return len(frames) / float(fps)

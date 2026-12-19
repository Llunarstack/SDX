"""Infer fps from frame count and duration seconds."""

from __future__ import annotations

from collections.abc import Sequence


def fps_from_duration(frames: Sequence, duration_s: float) -> float:
    d = float(duration_s)
    if d <= 0:
        return 0.0
    return len(frames) / d

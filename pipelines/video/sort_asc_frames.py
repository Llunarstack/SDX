"""Sort numeric frames ascending."""

from __future__ import annotations

from collections.abc import Sequence


def sort_asc_frames(frames: Sequence[float]) -> list[float]:
    return sorted(float(x) for x in frames)

"""Sort numeric frames descending."""

from __future__ import annotations

from collections.abc import Sequence


def sort_desc_frames(frames: Sequence[float]) -> list[float]:
    return sorted((float(x) for x in frames), reverse=True)

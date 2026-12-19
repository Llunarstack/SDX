"""Count numeric frames inside [lo, hi]."""

from __future__ import annotations

from collections.abc import Sequence


def within_count_frames(frames: Sequence[float], lo: float = 0.0, hi: float = 1.0) -> int:
    a, b = float(lo), float(hi)
    if a > b:
        a, b = b, a
    return sum(1 for x in frames if a <= float(x) <= b)

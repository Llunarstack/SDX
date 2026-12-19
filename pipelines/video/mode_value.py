"""Most frequent frame value (stable first on ties)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def mode_value(frames: Sequence[T]) -> T:
    if not frames:
        raise ValueError("frames must be non-empty")
    counts = Counter(frames)
    best = max(counts.values())
    for item in frames:
        if counts[item] == best:
            return item
    raise RuntimeError("unreachable")

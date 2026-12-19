"""Count occurrences of each distinct frame value."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def frequencies(frames: Sequence[T]) -> dict[T, int]:
    return dict(Counter(frames))

"""Shuffle frame order with a seed."""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def shuffle_frames(frames: Sequence[T], *, seed: int = 0) -> list[T]:
    items = list(frames)
    rng = random.Random(int(seed))
    rng.shuffle(items)
    return items

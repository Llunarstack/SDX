"""True if frame sequence is empty."""

from __future__ import annotations

from collections.abc import Sequence


def is_empty(frames: Sequence) -> bool:
    return len(frames) == 0

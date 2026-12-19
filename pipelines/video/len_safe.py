"""Length helper that accepts None as empty."""

from __future__ import annotations

from collections.abc import Sequence


def len_safe(frames: Sequence | None) -> int:
    return 0 if frames is None else len(frames)

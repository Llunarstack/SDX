"""Drop first n tokens."""

from __future__ import annotations

from collections.abc import Sequence

from utils.prompt.strip_tokens import strip_tokens


def drop_tokens(parts: Sequence[str], n: int) -> list[str]:
    if n < 0:
        raise ValueError("n must be >= 0")
    return strip_tokens(parts)[n:]

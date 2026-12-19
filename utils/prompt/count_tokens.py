"""Count non-empty tokens."""

from __future__ import annotations

from collections.abc import Sequence

from utils.prompt.strip_tokens import strip_tokens


def count_tokens(parts: Sequence[str]) -> int:
    return len(strip_tokens(parts))

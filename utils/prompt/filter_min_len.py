"""Keep tokens with length >= min_len."""

from __future__ import annotations

from collections.abc import Sequence

from utils.prompt.strip_tokens import strip_tokens


def filter_min_len(parts: Sequence[str], min_len: int) -> list[str]:
    m = max(0, int(min_len))
    return [t for t in strip_tokens(parts) if len(t) >= m]

"""Keep tokens with length <= max_len."""

from __future__ import annotations

from collections.abc import Sequence

from utils.prompt.strip_tokens import strip_tokens


def filter_max_len(parts: Sequence[str], max_len: int) -> list[str]:
    m = max(0, int(max_len))
    return [t for t in strip_tokens(parts) if len(t) <= m]

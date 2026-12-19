"""Count of stripped tokens."""

from __future__ import annotations

from collections.abc import Sequence

from utils.prompt.strip_tokens import strip_tokens


def token_len(parts: Sequence[str]) -> int:
    return len(strip_tokens(parts))

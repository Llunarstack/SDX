"""Count occurrences of a token."""

from __future__ import annotations

from collections.abc import Sequence

from utils.prompt.strip_tokens import strip_tokens


def count_token(parts: Sequence[str], token: str) -> int:
    t = str(token).strip()
    return sum(1 for x in strip_tokens(parts) if x == t)

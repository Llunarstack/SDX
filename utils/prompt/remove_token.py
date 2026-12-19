"""Remove all occurrences of a token."""

from __future__ import annotations

from collections.abc import Sequence

from utils.prompt.strip_tokens import strip_tokens


def remove_token(parts: Sequence[str], token: str) -> list[str]:
    t = str(token).strip()
    return [x for x in strip_tokens(parts) if x != t]

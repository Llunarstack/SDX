"""Total character count across tokens."""

from __future__ import annotations

from collections.abc import Sequence

from utils.prompt.strip_tokens import strip_tokens


def score_token_chars(parts: Sequence[str]) -> int:
    return sum(len(t) for t in strip_tokens(parts))

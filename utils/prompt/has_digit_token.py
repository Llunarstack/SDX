"""True if any token contains a digit."""

from __future__ import annotations

from collections.abc import Sequence

from utils.prompt.strip_tokens import strip_tokens


def has_digit_token(parts: Sequence[str]) -> bool:
    return any(any(ch.isdigit() for ch in t) for t in strip_tokens(parts))

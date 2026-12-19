"""True if any token has an uppercase letter."""

from __future__ import annotations

from collections.abc import Sequence

from utils.prompt.strip_tokens import strip_tokens


def has_upper_token(parts: Sequence[str]) -> bool:
    return any(any(ch.isupper() for ch in t) for t in strip_tokens(parts))

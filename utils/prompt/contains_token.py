"""True if token is present."""

from __future__ import annotations

from collections.abc import Sequence

from utils.prompt.find_token import find_token


def contains_token(parts: Sequence[str], token: str) -> bool:
    return find_token(parts, token) >= 0

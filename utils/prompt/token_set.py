"""Unique tokens as a set (unordered)."""

from __future__ import annotations

from collections.abc import Sequence

from utils.prompt.strip_tokens import strip_tokens


def token_set(parts: Sequence[str]) -> set[str]:
    return set(strip_tokens(parts))

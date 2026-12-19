"""Reverse token order."""

from __future__ import annotations

from collections.abc import Sequence

from utils.prompt.strip_tokens import strip_tokens


def reverse_tokens(parts: Sequence[str]) -> list[str]:
    return list(reversed(strip_tokens(parts)))

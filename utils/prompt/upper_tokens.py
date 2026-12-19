"""Uppercase all tokens."""

from __future__ import annotations

from collections.abc import Sequence


def upper_tokens(parts: Sequence[str]) -> list[str]:
    return [str(p).strip().upper() for p in parts if str(p).strip()]

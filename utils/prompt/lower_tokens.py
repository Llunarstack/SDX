"""Lowercase all tokens."""

from __future__ import annotations

from collections.abc import Sequence


def lower_tokens(parts: Sequence[str]) -> list[str]:
    return [str(p).strip().lower() for p in parts if str(p).strip()]

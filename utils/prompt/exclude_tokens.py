"""Prefix tokens as negatives with a leading 'no'."""

from __future__ import annotations

from collections.abc import Sequence


def exclude_tokens(items: Sequence[str]) -> str:
    parts = [f"no {str(x).strip()}" for x in items if str(x).strip()]
    return ", ".join(parts)

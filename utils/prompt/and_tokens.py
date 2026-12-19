"""Join tokens with ' and ' for natural language prompts."""

from __future__ import annotations

from collections.abc import Sequence


def and_tokens(parts: Sequence[str]) -> str:
    items = [str(p).strip() for p in parts if str(p).strip()]
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"

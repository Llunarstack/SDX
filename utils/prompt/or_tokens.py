"""Join tokens with ' or '."""

from __future__ import annotations

from collections.abc import Sequence


def or_tokens(parts: Sequence[str]) -> str:
    items = [str(p).strip() for p in parts if str(p).strip()]
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return " or ".join(items)

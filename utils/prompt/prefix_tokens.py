"""Prefix every token with a tag."""

from __future__ import annotations

from collections.abc import Sequence


def prefix_tokens(parts: Sequence[str], prefix: str) -> list[str]:
    p = str(prefix)
    return [f"{p}{str(x).strip()}" for x in parts if str(x).strip()]

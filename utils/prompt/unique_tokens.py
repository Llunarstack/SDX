"""Deduplicate tokens preserving first occurrence order."""

from __future__ import annotations

from collections.abc import Sequence

from utils.prompt.strip_tokens import strip_tokens


def unique_tokens(parts: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for t in strip_tokens(parts):
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out

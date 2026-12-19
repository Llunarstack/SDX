"""Deduplicate tokens preserving order."""

from __future__ import annotations

from collections.abc import Sequence


def dedupe_tokens(parts: Sequence[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for p in parts:
        s = str(p).strip()
        if not s or s in seen:
            continue
        seen.add(s)
        out.append(s)
    return out

"""Join multiple style token fragments."""

from __future__ import annotations

from collections.abc import Sequence


def style_mix_tokens(parts: Sequence[str]) -> str:
    cleaned = [str(p).strip() for p in parts if str(p).strip()]
    return ", ".join(cleaned)

"""Suffix every token with a tag."""

from __future__ import annotations

from collections.abc import Sequence


def suffix_tokens(parts: Sequence[str], suffix: str) -> list[str]:
    s = str(suffix)
    return [f"{str(x).strip()}{s}" for x in parts if str(x).strip()]

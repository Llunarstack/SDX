"""Flatten nested string sequences into stripped tokens."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from utils.prompt.strip_tokens import strip_tokens


def flatten_tokens(*parts: str | Sequence[str] | Iterable[str]) -> list[str]:
    flat: list[str] = []
    for p in parts:
        if isinstance(p, str):
            flat.append(p)
        else:
            flat.extend(str(x) for x in p)
    return strip_tokens(flat)

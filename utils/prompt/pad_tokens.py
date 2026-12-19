"""Pad token list to length with filler."""

from __future__ import annotations

from collections.abc import Sequence

from utils.prompt.strip_tokens import strip_tokens


def pad_tokens(parts: Sequence[str], length: int, fill: str = "") -> list[str]:
    if length < 0:
        raise ValueError("length must be >= 0")
    toks = strip_tokens(parts)
    if len(toks) >= length:
        return toks[:length]
    return toks + [str(fill)] * (length - len(toks))

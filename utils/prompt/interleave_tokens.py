"""Interleave two token sequences."""

from __future__ import annotations

from collections.abc import Sequence

from utils.prompt.strip_tokens import strip_tokens


def interleave_tokens(a: Sequence[str], b: Sequence[str]) -> list[str]:
    aa = strip_tokens(a)
    bb = strip_tokens(b)
    out: list[str] = []
    n = max(len(aa), len(bb))
    for i in range(n):
        if i < len(aa):
            out.append(aa[i])
        if i < len(bb):
            out.append(bb[i])
    return out
